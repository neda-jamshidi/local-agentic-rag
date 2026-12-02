"""Durable upload jobs around the existing extraction, chunking and dual indexes.

No new retrieval path: each ready job is an ordinary immutable Registry generation.
A separate worker process bounds the lifetime of BGE imports/weights. Publication
is explicit, compare-and-swap protected, and occurs only after index validation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from contextvars import copy_context
import time
from datetime import datetime, timezone
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import uuid

from local_rag.core.artifacts import digest, read_json, write_json
from local_rag.core.observability import child_environment, event, exception, log_context, observed, span
from local_rag.document_admin.contracts import UploadDocument
from local_rag.pipeline import registry_for, index_generation, validate_indexes

CODE_ROOT = Path(__file__).resolve().parents[3]


def now():
    return datetime.now(timezone.utc).isoformat()


class AdminError(ValueError):
    def __init__(self, code, message, status=409):
        super().__init__(message)
        self.code, self.status = code, status


class DocumentAdmin:
    @observed("admin.initialize")
    def __init__(self, root, *, start_jobs=True, recover_interrupted=True, candidate_validator=None):
        self.root = Path(root).resolve()
        from local_rag.core.bootstrap import ensure_workspace
        ensure_workspace(self.root)
        self.directory = self.root / 'data/document_admin'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / 'jobs.sqlite3'
        self.registry = registry_for(self.root)
        self.start_jobs = start_jobs
        self._candidate_validator = candidate_validator or self._verify_candidate
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='document-admin') if start_jobs else None
        self._mutex = threading.RLock()
        self._process = None
        self._closed = False
        with self._db() as db:
            db.execute('CREATE TABLE IF NOT EXISTS upload_jobs (job_id TEXT PRIMARY KEY, sha256 TEXT NOT NULL UNIQUE, document_id TEXT NOT NULL, revision TEXT NOT NULL, job_json TEXT NOT NULL, UNIQUE(document_id, revision))')
        event("database.schema_initialized", level="DEBUG", database="document_jobs")
        if recover_interrupted:
            self._recover_interrupted()

    @contextmanager
    def _db(self):
        started = time.perf_counter()
        event("database.transaction.started", level="DEBUG", database="document_jobs")
        db = sqlite3.connect(self.database, timeout=30)
        try:
            yield db
            db.commit()
            event("database.transaction.committed", level="DEBUG", database="document_jobs", duration_ms=(time.perf_counter()-started)*1000)
        except BaseException as exc:
            exception("database.transaction.rolled_back", exc, database="document_jobs", duration_ms=(time.perf_counter()-started)*1000)
            db.rollback()
            raise
        finally:
            db.close()

    @contextmanager
    def _exclusive(self, name='.admin.lock'):
        with self._mutex, (self.directory / name).open('a') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise AdminError('admin_busy', 'Un altro processo documentale è attivo. Attendi e aggiorna.') from exc
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    @observed("admin.recover_interrupted")
    def _recover_interrupted(self):
        try:
            with self._exclusive('.worker.lock'):
                # Recovery must cover the complete durable queue, independently
                # of the recent-job limit used by the administration page.
                with self._db() as db:
                    jobs = [json.loads(row[0]) for row in db.execute('SELECT job_json FROM upload_jobs')]
                for job in jobs:
                    if job['status'] in {'queued', 'processing'}:
                        self._update(job['job_id'], status='failed', stage='interrupted',
                                     message='Elaborazione interrotta. La revisione attiva è invariata; premi Riprova.', progress=0)
        except AdminError:
            event('admin.recovery_deferred', level='WARNING', reason='live_worker_lock')
            pass  # Another live worker still owns the persistent processing lock.

    def _verify_candidate(self, generation_id):
        from local_rag.agentic.evidence import _verified_context
        return _verified_context(self.root, generation_id=generation_id)

    def close(self):
        self._closed = True
        with self._mutex:
            process = self._process
            if process and process.poll() is None:
                process.terminate()
        if self._pool:
            self._pool.shutdown(wait=True, cancel_futures=True)

    def _raw_job(self, job_id):
        with self._db() as db:
            row = db.execute('SELECT job_json FROM upload_jobs WHERE job_id=?', (job_id,)).fetchone()
        if not row:
            raise AdminError('not_found', 'Elaborazione non trovata.', 404)
        return json.loads(row[0])

    def _update(self, job_id, **changes):
        with self._db() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT job_json FROM upload_jobs WHERE job_id=?', (job_id,)).fetchone()
            if not row:
                raise AdminError('not_found', 'Elaborazione non trovata.', 404)
            value = {**json.loads(row[0]), **changes, 'updated_at': now()}
            db.execute('UPDATE upload_jobs SET job_json=? WHERE job_id=?', (json.dumps(value, ensure_ascii=False), job_id))
        event('admin.job_updated', level='WARNING' if value['status'] == 'failed' else 'INFO', job_id=job_id, status=value['status'], stage=value['stage'], progress=value['progress'], generation_id=value.get('generation_id'))
        return value

    def job(self, job_id):
        value = self._raw_job(job_id)
        active = self.registry.get_active_versions()
        if value.get('version_id') and active.get(value['document_id']) == value['version_id']:
            value.update(status='active', message='Revisione attiva e disponibile al recupero documentale.', progress=100)
        elif value['status'] == 'active':
            value.update(status='superseded', message='Revisione storica conservata, esclusa dal recupero attivo.')
        return {key: val for key, val in value.items() if key not in {'source_path', 'metadata'}}

    def list_jobs(self):
        with self._db() as db:
            ids = [row[0] for row in db.execute('SELECT job_id FROM upload_jobs ORDER BY rowid DESC LIMIT 50')]
        return {'prototype': True, 'jobs': [self.job(value) for value in ids]}

    def documents(self):
        with self._db() as db:
            uploaded = {row[0]: json.loads(row[1])['uploaded_at']
                        for row in db.execute('SELECT sha256,job_json FROM upload_jobs')}
        grouped = {}
        for version in self.registry.list_versions():
            doc_id = version['document_id']
            family = grouped.setdefault(doc_id, {'document_id': doc_id, 'title': version['title'],
                                                 'active_version_id': None, 'versions': []})
            safe = {key: version.get(key) for key in ('version_id', 'filename', 'title', 'revision', 'language',
                    'registered_at', 'status', 'sha256', 'authority', 'scope', 'document_format')}
            safe['uploaded_at'] = uploaded.get(version['sha256'])
            family['versions'].append(safe)
            if version['status'] == 'active':
                family.update(title=version['title'], active_version_id=version['version_id'])
        active = self.registry.get_active_generation()
        return {'prototype': True, 'active_generation': active['generation_id'] if active else None,
                'documents': list(grouped.values())}

    @observed("admin.upload")
    def upload(self, payload):
        request = UploadDocument.model_validate(payload)
        try:
            content = request.decoded()
        except ValueError as exc:
            raise AdminError('invalid_document', str(exc), 422) from exc
        sha = hashlib.sha256(content).hexdigest()
        with self._exclusive():
            with self._db() as db:
                row = db.execute('SELECT job_id,job_json FROM upload_jobs WHERE sha256=?', (sha,)).fetchone()
            if row:
                previous = json.loads(row[1])
                if ((request.document_id and request.document_id != previous['document_id']) or
                        request.revision != previous['revision']):
                    raise AdminError('duplicate_content', 'Questo contenuto è già registrato con una diversa identità o revisione.')
                return {**self.job(row[0]), 'duplicate': True}
            versions = self.registry.list_versions()
            same = next((version for version in versions if version['sha256'] == sha), None)
            if same:
                if request.revision != same['revision'] or (request.document_id and request.document_id != same['document_id']):
                    raise AdminError('duplicate_content', 'Il file è identico a una revisione già registrata; nessuna nuova indicizzazione.')
                # Register only a receipt for already-existing source bytes, never reindex.
                document_id, status = same['document_id'], 'duplicate'
            else:
                document_id = request.document_id or ('DOC-' + uuid.uuid4().hex[:16])
                family = [value for value in versions if value['document_id'] == document_id]
                if request.document_id and not family:
                    raise AdminError('not_found', 'Famiglia documentale non trovata.', 404)
                if any(value['revision'].casefold() == request.revision.casefold() for value in family):
                    raise AdminError('revision_exists', 'La revisione dichiarata esiste già con un contenuto diverso.')
                with self._db() as db:
                    if db.execute('SELECT 1 FROM upload_jobs WHERE document_id=? AND lower(revision)=lower(?)',
                                  (document_id, request.revision)).fetchone():
                        raise AdminError('revision_exists', 'Questa revisione ha già un caricamento. Aggiorna o riprova quello esistente.')
                status = 'queued'
            active = self.registry.get_active_generation()
            active = active or {'generation_id': None, 'versions': {}}
            suffix = Path(request.filename).suffix.lower()
            source = self.directory / 'uploads' / (sha + suffix)
            source.parent.mkdir(parents=True, exist_ok=True)
            if not source.exists():
                with source.open('xb') as stream:
                    stream.write(content)
            if hashlib.sha256(source.read_bytes()).hexdigest() != sha:
                raise AdminError('source_changed', 'La copia del caricamento non supera la verifica di integrità.')
            previous = active['versions'].get(document_id)
            metadata = {'document_id': document_id, 'filename': request.filename, 'title': request.title,
                        'revision': request.revision, 'language': request.language, 'authority': 'unreviewed',
                        'scope': [request.scope], 'ingestion_profile': 'admin', 'expected_sha256': sha,
                        'supersedes_version_id': previous}
            warnings = ['Autorità del documento non verificata: nessuna precedenza o regola di sicurezza viene ereditata dal corpus originale.',
                        'Riferimenti e possibili conflitti di autorità richiedono revisione umana; gli estratti non autorizzano interventi.']
            if previous:
                warnings.append('L’attivazione sostituisce solo la revisione selezionata; la precedente rimane nello storico.')
            job = {'prototype': True, 'job_id': 'JOB-' + uuid.uuid4().hex, 'status': status,
                   'stage': 'duplicate' if same else 'queued', 'message': 'File già registrato; nessuna indicizzazione.' if same else 'Caricamento salvato; in attesa di elaborazione.',
                   'progress': 100 if same else 0, 'uploaded_at': now(), 'updated_at': now(),
                   'filename': request.filename, 'title': request.title, 'revision': request.revision,
                   'language': request.language, 'document_id': document_id, 'sha256': sha,
                   'version_id': same['version_id'] if same else None, 'generation_id': None,
                   'base_generation_id': active['generation_id'], 'base_version_id': previous,
                   'warnings': warnings, 'duplicate': bool(same), 'metadata': metadata, 'source_path': str(source)}
            with self._db() as db:
                db.execute('INSERT INTO upload_jobs VALUES (?,?,?,?,?)',
                           (job['job_id'], sha, document_id, request.revision, json.dumps(job, ensure_ascii=False)))
        event('admin.upload_recorded', job_id=job['job_id'], document_id=document_id, source_sha256=sha, duplicate=bool(same), status=status)
        if not same and self.start_jobs:
            self._schedule(job['job_id'])
        return self.job(job['job_id'])

    def _schedule(self, job_id):
        # ContextVars do not cross executor threads unless copied explicitly.
        self._pool.submit(copy_context().run, self._spawn_worker, job_id)

    @observed("admin.spawn_worker")
    def _spawn_worker(self, job_id):
        if self._closed:
            return
        path = self.directory / 'logs'
        path.mkdir(exist_ok=True)
        attempt = uuid.uuid4().hex[:12]
        try:
            with (path / f'{job_id}-{attempt}.log').open('x') as log:
                with self._mutex:
                    if self._closed:
                        return
                    self._process = subprocess.Popen([sys.executable, str(CODE_ROOT / 'scripts/document_admin_worker.py'),
                        '--root', str(self.root), '--job-id', job_id], cwd=CODE_ROOT, env=child_environment(), stdout=log, stderr=subprocess.STDOUT)
                    process = self._process
                try:
                    event('admin.worker_started', job_id=job_id, worker_pid=process.pid)
                    code = process.wait(timeout=900)
                    event('admin.worker_finished', job_id=job_id, returncode=code)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
                    raise RuntimeError('Tempo massimo di elaborazione superato (15 minuti).')
                observed = self._raw_job(job_id)
                if code != 0 and (observed['status'] == 'queued' or
                                  observed['status'] == 'processing' and observed.get('worker_pid') == process.pid):
                    raise RuntimeError('Worker interrotto; controlla i log e riprova. La revisione attiva è invariata.')
        except Exception as exc:
            exception('admin.worker_failed', exc, job_id=job_id)
            self._update(job_id, status='failed', stage='failed', message=str(exc), progress=0)
        finally:
            with self._mutex:
                self._process = None

    def process(self, job_id, *, tokenizer=None, encoder_factory=None):
        """Worker/test entry: the SAME existing chunker and dual-index builder."""
        # Keep source labels private until contained failures have been logged.
        with ExitStack() as privacy, span("admin.process"):
            try:
                with self._exclusive('.worker.lock'):
                    job = self._raw_job(job_id)
                    privacy.enter_context(log_context(root=self.root, sensitive_values=(job.get('filename', ''), job.get('title', ''), job.get('source_path', ''))))
                    if job['status'] not in {'queued', 'failed'}:
                        return self.job(job_id)
                    base = self.registry.get_active_generation()
                    if base is None:
                        from local_rag.core.bootstrap import initial_index_config
                        base = {'generation_id': None, 'versions': {}, 'config': initial_index_config(self.root)}
                    if base['versions'].get(job['document_id']) not in {job['base_version_id'], job['version_id']}:
                        raise AdminError('revision_conflict', 'La revisione attiva dello stesso documento è cambiata. Carica una nuova revisione esplicita.')
                    self._update(job_id, status='processing', stage='extracting', progress=10,
                                 message='Estrazione locale di testo, titoli, tabelle e procedure.', base_generation_id=base['generation_id'], worker_pid=os.getpid())
                    from local_rag.ingestion import extract_document, chunk_document
                    from local_rag.models.embedding import LocalTokenizer
                    document = extract_document(Path(job['source_path']), job['metadata'])
                    tokenizer = tokenizer or LocalTokenizer(self.root / 'data/models/bge-m3', self.root)
                    chunks = chunk_document(document, tokenizer, max_tokens=base['config'].get('max_tokens', 256),
                                            overlap_tokens=base['config'].get('overlap_tokens', 40))
                    if not chunks or len(chunks) > 512:
                        raise ValueError('Il documento deve produrre da 1 a 512 segmenti; riduci o suddividi il file.')
                    self.registry.register_document(document, job['source_path'])
                    all_chunks = ([c for c in self.registry.get_chunks(base['generation_id']) if c['document_id'] != job['document_id']] if base['generation_id'] else []) + chunks
                    if len(all_chunks) > 2048:
                        raise ValueError('Limite del prototipo: massimo 2048 segmenti nel corpus attivo.')
                    versions = {**base['versions'], job['document_id']: document['version_id']}
                    config = copy.deepcopy(base['config'])
                    config['pipeline_version'] = 'admin-intake-v1'
                    manifest = config.setdefault('manifest', {})
                    manifest['documents'] = [m for m in manifest.get('documents', []) if m['document_id'] != job['document_id']] + [job['metadata']]
                    config['admin_intake'] = {'base_generation_id': base['generation_id'], 'version_id': document['version_id'],
                                              'authority_review': 'unreviewed; original corpus rules not inherited'}
                    generation_id = 'gen_' + digest({'versions': versions, 'config': config, 'chunks': all_chunks})[:24]
                    target = self.root / 'data/extracted' / generation_id
                    for alias, version in versions.items():
                        if alias == job['document_id']:
                            extraction = document
                        else:
                            original = self.root / 'data/extracted' / base['generation_id'] / f'{alias}.json'
                            if original.exists():
                                extraction = read_json(original)
                            else:
                                source_meta = self.registry.get_document(version)
                                extraction = {**source_meta, **self.registry.get_extractions(version)[-1]}
                        write_json(target / f'{alias}.json', extraction, immutable=True)
                    write_json(target / 'chunks.json', all_chunks, immutable=True)
                    self.registry.create_generation(generation_id, versions, config, all_chunks, self.root / 'data/indexes' / generation_id)
                    warnings = job['warnings'] + [str(w) for w in document.get('warnings', [])]
                    references = sum(len(block.get('references', [])) for block in document.get('blocks', []))
                    if references:
                        warnings.append(f'{references} riferimenti rilevati e non risolti: nessuna dipendenza è stata approvata automaticamente.')
                    self._update(job_id, stage='indexing', progress=40, version_id=document['version_id'], generation_id=generation_id,
                                 warnings=list(dict.fromkeys(warnings)), message='Indicizzazione BGE-M3, ChromaDB e BM25; la revisione attiva resta disponibile.')
                    staged = self.registry.get_generation(generation_id)
                    if staged['ready']:
                        try:
                            validate_indexes(self.registry, generation_id)
                        except (ValueError, OSError):
                            self.registry.reset_index_readiness(generation_id, decision='Explicit retry rebuilds damaged unpublished indexes; preserve failed artifacts')
                    result = index_generation(self.root, generation_id, encoder_factory=encoder_factory)
                    self._update(job_id, stage='validating', progress=90, message='Verifica delle identità, delle fonti e di entrambi gli indici.')
                    validate_indexes(self.registry, generation_id)
                    self._candidate_validator(generation_id)
                    self._update(job_id, status='ready', stage='ready', progress=100, index_result=result,
                                 message='Indicizzazione verificata. Rivedi gli avvisi e attiva esplicitamente la revisione.',
                                 cache_policy='generation_scoped: old query vectors are retained but cannot match this new generation')
                    return self.job(job_id)
            except Exception as exc:
                exception('admin.processing_failed', exc, job_id=job_id)
                if isinstance(exc, AdminError) and exc.code == 'admin_busy':
                    raise  # Never relabel a job owned by another live worker as failed.
                self._update(job_id, status='failed', stage='failed', progress=0,
                             message=f'Elaborazione non completata: {exc}. La revisione precedente resta attiva.')
                return self.job(job_id)

    @observed("admin.retry")
    def retry(self, job_id):
        with self._exclusive():
            job = self._raw_job(job_id)
            if job['status'] != 'failed':
                raise AdminError('not_retryable', 'È possibile riprovare solo un’elaborazione fallita.')
            active = self.registry.get_active_generation() or {'generation_id': None, 'versions': {}}
            warnings = list(job['warnings'])
            if active['generation_id'] != job['base_generation_id']:
                warnings.append('Nuovo tentativo sulla generazione attiva corrente; il contenuto e i metadati della revisione caricata restano immutabili.')
            self._update(job_id, status='queued', stage='queued', progress=0,
                         base_generation_id=active['generation_id'], base_version_id=active['versions'].get(job['document_id']),
                         warnings=list(dict.fromkeys(warnings)), message='Nuovo tentativo richiesto esplicitamente.')
        if self.start_jobs:
            self._schedule(job_id)
        return self.job(job_id)

    @observed("admin.activate")
    def activate(self, job_id, *, acknowledge_warnings):
        event('admin.activation_requested', job_id=job_id, acknowledged=acknowledge_warnings is True)
        if acknowledge_warnings is not True:
            raise AdminError('review_required', 'Leggi e conferma gli avvisi prima dell’attivazione.')
        with self._exclusive():
            job = self._raw_job(job_id)
            active = self.registry.get_active_generation() or {'generation_id': None, 'versions': {}}
            if job.get('generation_id') is not None and active['generation_id'] == job.get('generation_id'):
                return self.job(job_id)
            if job['status'] != 'ready':
                raise AdminError('not_ready', 'La revisione non ha completato l’indicizzazione e la verifica.')
            if active['generation_id'] != job['base_generation_id']:
                self._update(job_id, status='failed', stage='stale', message='Il corpus è cambiato. Riprova per ricostruire una generazione coerente.', progress=0)
                raise AdminError('stale_generation', 'Il corpus è cambiato: riprova l’elaborazione prima di attivare.')
            try:
                validate_indexes(self.registry, job['generation_id'])
                self._candidate_validator(job['generation_id'])
            except (ValueError, OSError) as exc:
                exception('admin.activation_validation_failed', exc, job_id=job_id)
                self._update(job_id, status='failed', stage='validation_failed', progress=0,
                             message=f'Verifica pre-attivazione fallita: {exc}. La revisione attiva resta invariata; riprova o ricarica il documento.')
                raise AdminError('candidate_invalid', 'Le fonti o gli indici non superano la verifica. La revisione precedente resta attiva.') from exc
            self.registry.publish_generation(job['generation_id'],
                decision=f'Prototype admin explicitly activated {job["document_id"]} revision {job["revision"]}; authority remains unreviewed',
                expected_active_generation=job['base_generation_id'],
                expect_no_active_generation=job['base_generation_id'] is None)
            self._update(job_id, status='active', stage='active', progress=100,
                         message='Revisione attivata. La precedente è conservata; le query in cache della vecchia generazione non vengono riutilizzate.')
        return self.job(job_id)
