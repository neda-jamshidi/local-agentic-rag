# Local Agentic RAG

A local Python application for retrieving evidence from private documents, displaying source-grounded answers, and demonstrating controlled inventory and maintenance workflows. FastAPI serves the backend; Streamlit provides the interface; LangGraph coordinates persistent requests and human approval.

![Local Agentic RAG assistant showing the navigation sidebar, empty document library, and message box with a chatbot sticker](docs/interface.png)

**The repository includes the application, documentation, tests, and empty configuration templates.** Documents, models, indexes, operational databases, conversations, predictions, logs, evaluation labels and execution artifacts remain on your computer. No customer corpus or original execution history is distributed.

The interface starts with an empty document library. It does not need an LLM or embedding model merely to open. Document questions abstain with setup guidance until a corpus is indexed and explicitly activated.

## Contents

- [Features and boundaries](#features-and-boundaries)
- [Architecture](#architecture)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Configure local models](#configure-local-models)
- [Upload and activate documents](#upload-and-activate-documents)
- [Use the interface](#use-the-interface)
- [Command-line and API access](#command-line-and-api-access)
- [Safety, citations and approval](#safety-citations-and-approval)
- [Private local configuration](#private-local-configuration)
- [Logging and troubleshooting](#logging-and-troubleshooting)
- [Testing and evaluation](#testing-and-evaluation)
- [Publish the code to GitHub](#publish-the-code-to-github)
- [Limitations and production work](#limitations-and-production-work)

## Features and boundaries

| Component | Implemented behavior |
| --- | --- |
| Document administration | Local PDF/DOCX upload, metadata, revisions, processing status, retry and explicit activation |
| Extraction and chunking | Text, headings, tables, procedures and source locations; bounded chunks retain provenance |
| Version registry | SQLite registry, immutable source identities and one active corpus generation |
| Retrieval | BM25 and BGE-M3 semantic retrieval in ChromaDB; controlled bilingual expansion and RRF, initially `k=60` |
| Reranking | Optional local BGE-Reranker-v2-M3 stage |
| Responses | Source-extractive primary answer; optional separately labeled Qwen candidate with structured JSON |
| Validation | Separate mechanical, citation, safety, scope and bounded PPE coverage checks |
| Source dependencies | Private, human-reviewed structural configuration; no source-specific authority rules are bundled |
| Workflow | Persistent LangGraph routing, SQLite checkpoints and explicit human approval for simulated draft writes |
| Tools | Simulated inventory reads and CMMS draft work orders; no real maintenance execution |
| Logging | Correlated, redacted JSON events, per-stage timing and process-safe rotating local log |

The interface is primarily Italian. English and Italian source text is preserved, and embeddings support multilingual retrieval. A fresh upload is labeled **unreviewed**: indexing and activation do not establish its authority, resolve its dependencies or authorize a procedure.

## Architecture

```mermaid
flowchart TD
    UI[Streamlit interface] --> API[Loopback FastAPI]
    API --> G[LangGraph + SQLite checkpoints]
    G --> R[Query normalization and bilingual expansion]
    R --> B[BM25 lexical index]
    R --> E[BGE-M3 + ChromaDB]
    B --> F[Reciprocal Rank Fusion]
    E --> F
    F --> K[Optional multilingual reranker]
    F --> D[Version and dependency checks]
    K --> D
    D --> X[Verified source excerpts]
    D --> Q[Optional local Qwen through LM Studio]
    Q --> V[Structured output and separate validation checks]
    X --> UI
    V --> UI
    G --> T[Simulated inventory / CMMS reads]
    G --> P[Immutable draft proposal]
    P --> H[Explicit human decision]
    H --> W[Authorized simulated write]
    W --> S[SQLite operations store]
    G --> L[Local structured logging]
```

Heavy models run sequentially in bounded stages. The runtime verifies local model state before BGE inference, uses small batches, checks token lengths and releases model resources. A loaded unrelated LM Studio model can prevent semantic inference; a labeled BM25 fallback may be used, while all evidence and safety checks remain active.

## Repository structure

```text
local-agentic-rag/
├── README.md
├── pyproject.toml
├── requirements.txt
├── requirements.lock.txt
├── .gitignore
├── .gitattributes
├── .editorconfig
├── config/
│   ├── hybrid.json
│   ├── corpus.example.json
│   └── references.example.json
├── scripts/
│   ├── start_demo.py             # Start backend and interface together
│   ├── agent.py                  # Backend entry point
│   ├── dashboard.py              # Streamlit entry point
│   ├── manage.py                 # Ingestion/indexing/retrieval commands
│   ├── register_models.py        # Register existing local model directories
│   ├── rag_validate.py           # Current RAG command-line entry point
│   ├── document_admin_worker.py
│   ├── model_validation_worker.py
│   ├── rag_observed_worker.py
│   ├── rag_optimized_worker.py
│   ├── rag_worker.py
│   ├── run_tests.py
│   └── check_public_repo.py      # Inspect the exact files being shared
├── src/local_rag/
│   ├── core/                    # Bootstrap, artifacts, privacy-aware logging
│   ├── ingestion/               # PDF/DOCX extraction and chunking
│   ├── storage/                 # Document registry and active versions
│   ├── retrieval/               # BM25, Chroma, expansion, caching and RRF
│   ├── references/              # Reviewed dependencies and authority
│   ├── generation/              # Evidence, citations and validation guards
│   ├── models/                  # Local assets, embeddings, reranker and Qwen
│   ├── agentic/                 # API, graph, tool gateway and diagnostics
│   ├── mock_services/           # Simulated operational contracts and store
│   ├── document_admin/          # Upload, processing and activation
│   ├── ui/                      # Streamlit views and validated HTTP client
│   ├── pipeline.py
│   ├── resource_pipeline.py
│   └── model_validation.py
├── evaluation/runners/retrieval.py
├── tests/
│   ├── unit/
│   └── integration/
└── docs/
    └── VERIFICATION.md
```

These paths are created **locally at runtime and ignored by Git**:

```text
config/corpus.json              # Private document manifest
config/references.json          # Private reviewed authority/dependency configuration
config/models.local.json        # Private model paths and asset hashes
data/                          # Uploads, registries, indexes, operations and checkpoints
artifacts/                     # Raw local execution/diagnostic records
logs/app.log                   # Central structured log, plus rotated backups
.cache/                        # Local library caches
.venv/                         # Project-local Python environment
```

## Quick start

The full local model configuration targets **Python 3.12 on Apple Silicon macOS**. The included dependency lock records that environment and should not be assumed portable to other platforms. Windows is not supported by the current `fcntl` locking implementation. Linux/CPU model execution needs explicit configuration and separate resource validation.

From this repository directory:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/start_demo.py
```

Open:

- Interface: `http://127.0.0.1:8501`
- API documentation: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/health`

On an empty workspace, health reports `corpus_ready: false` and `generation_id: "unconfigured"`. The document administration page is available. Startup creates private configuration and SQLite files locally; it does not download models or copy source documents.

`Ctrl+C` stops the two child services started by the launcher. Session and draft records persist locally. If ports are occupied, choose different ports without stopping unrelated processes:

```bash
.venv/bin/python scripts/start_demo.py --api-port 8001 --ui-port 8502
```

For exact installation on the recorded macOS ARM64 environment, `requirements.lock.txt` contains transitive pins and distribution hashes. Use it only when its platform-specific wheels match your environment:

```bash
.venv/bin/python -m pip install --require-hashes -r requirements.lock.txt
```

Dependency installation requires network access. Application inference uses local models; no model download occurs implicitly.

## Configure local models

### Embeddings and optional reranking

Obtain the model files separately, following their respective licenses. Supported adapters use `BAAI/bge-m3` and optionally `BAAI/bge-reranker-v2-m3`. They are not included in this repository.

Register existing complete local snapshot directories. Replace the example paths with your own:

```bash
.venv/bin/python scripts/register_models.py \
  --bge-m3 /absolute/path/to/bge-m3 \
  --reranker /absolute/path/to/bge-reranker-v2-m3

.venv/bin/python scripts/register_models.py --check
```

Omit `--reranker` if you do not need reranking. Registration computes local file identities and references the original directories; it does not duplicate, download or load model weights. Private paths are written to ignored `config/models.local.json`. Identical registration is idempotent. Changed registrations require explicit `--update`; existing indexes must be rebuilt if their embedding identity changes.

BGE-M3 is required for initial semantic indexing. An empty UI does not need it. Model registration verifies local asset identity, not upstream authenticity or model quality.

### Qwen and LM Studio

The default optional candidate adapter expects the following model installed separately through LM Studio:

```text
lmstudio-community/Qwen3-4B-Instruct-2507-MLX-4bit
```

The comparison adapter also supports `Qwen2.5-3B-Instruct-MLX-4bit`. Model/tokenizer folders are resolved under the current user's `.lmstudio/models/`; the `lms` executable is expected under `.lmstudio/bin/lms`.

Start LM Studio's local server at `http://127.0.0.1:1234`. Before indexing or a new semantic query, leave the server reachable and unload model instances from memory. Do not delete the model files. The adapters rely on LM Studio's model-state endpoint and structured JSON support; incompatible server versions fail explicitly.

Generation uses a 4096-token context configuration with explicit prompt/output reserves. The UI's **Candidato Qwen3** option is off initially. Enabling it requests an experimental candidate; it does not replace the primary source-extractive response or waive validation.

## Upload and activate documents

1. Start the interface and open **Documenti** / document administration.
2. Select a PDF or DOCX, supply its title, revision, language and scope, and submit the upload. The current limit is 10 MiB per file.
3. For indexing, register BGE-M3 locally and keep LM Studio reachable without another model loaded.
4. Refresh processing status. Extraction and both indexes must succeed before activation is offered.
5. Review the warnings and explicitly activate the prepared revision.
6. Return to the conversation and ask a question grounded in that document.

The first document can create the first corpus generation. Later revisions retain earlier sources and indexes. Publication checks the expected active generation atomically: a stale processing job cannot silently replace a newer corpus.

Scanned image-only PDFs are not OCR-processed. An upload with insufficient extractable content fails rather than creating unsupported evidence. DOCX citations use structural locations; PDF citations retain physical pages. Original uploaded bytes are preserved locally.

Upload activation establishes search availability, **not reviewed authority**. Unreviewed sources do not inherit relationships from unrelated documents. Procedural, missing-evidence and conflicting-source cases remain bounded or abstained.

## Use the interface

The interface offers document questions, simulated inventory search, simulated work-order lookup, draft proposals, persistent sessions and execution diagnostics. It retains original source excerpts and citations. Candidate diagnostics show generation status, validation dimensions and rejection reasons separately.

A fresh installation has **no catalog parts**. A clearly labeled fictional asset and initial simulated draft may be created by the local mock service at startup. They are generated demonstration records, not bundled customer data.

For source-linked inventory identities, an administrator must configure reviewed private catalog mappings. Stock quantities and warehouse positions remain simulated. A work-order draft is never permission to perform maintenance.

A proposal is bound to the session, exact payload hash and evidence generation. Only an explicit decision can execute its simulated draft write. Changes in evidence, expiry or identity mismatch block execution. Recovery reads persisted state and does not blindly repeat an uncertain write.

## Command-line and API access

Inspect local document versions:

```bash
.venv/bin/python scripts/manage.py versions
```

After an active corpus exists, run independent retrieval:

```bash
.venv/bin/python scripts/manage.py retrieve --method lexical --query "your document question" --top-k 8
.venv/bin/python scripts/manage.py retrieve --method semantic --query "your document question" --top-k 8
```

Run the current RAG pipeline, preserving a new local artifact directory:

```bash
.venv/bin/python scripts/rag_validate.py ask \
  --question "your document question" \
  --extractive-only \
  --output artifacts/my-query
```

Remove `--extractive-only` to request the optional Qwen candidate. Add `--rerank` only after registering the reranker. Existing output directories are not overwritten. Use `--help` to inspect token budgets, cache controls and generation selection.

The API binds to loopback. Principal routes include:

| Route | Purpose |
| --- | --- |
| `GET /health` | Backend and corpus readiness |
| `POST /chat` | Submit a typed request and route it through the graph |
| `GET /sessions/{session_id}/conversation` | Restore conversation and pending action state |
| `GET /sessions/{session_id}/trace` | Inspect a request's execution trace |
| `POST /sessions/{session_id}/recover` | Recover eligible checkpoint state |
| `GET /actions/{proposal_id}` | Read the exact proposal for a session |
| `POST /actions/{proposal_id}/decision` | Explicit, payload-bound approval or rejection |
| `/admin/*` | Document upload, jobs, retry and activation |
| `/mock/inventory/*`, `/mock/cmms/*` | Simulated operational tools |

Use the interactive `/docs` schemas for required request fields. HTTP success and graph completion do not imply that a generated candidate passed every check.

## Safety, citations and approval

- Evidence and citations bind to pinned document versions, hashes, source spans and locations.
- Mandatory dependencies are expanded independently of ranking when privately reviewed rules are available.
- Missing references, cycles, conflicting instructions or context overflow never become invented procedure steps.
- Candidate IDs, schema/mechanical checks, citation validity, safety, scope and bounded PPE completeness are separate dimensions.
- Safety-critical paraphrases can be withheld in favor of exact source excerpts. Exact-span coverage can conservatively reject valid unrecognized paraphrases.
- The current optional candidate path does not treat the generating model as an independent factual verifier.
- No automatic pass certifies general factual correctness, full procedure completeness, operational safety or authorization.
- Approval applies to a simulated administrative write, not to the underlying maintenance activity.

## Private local configuration

`config/hybrid.json` contains generic retrieval settings and bilingual terminology. It contains no question answers or customer-specific labels. Query expansion preserves exact technical identifiers; cache misses can compute a new query embedding when local model resources are available.

Startup creates empty `config/corpus.json` and `config/references.json` without overwriting existing files. The matching `.example.json` files are safe empty templates. Keep populated configurations private.

Advanced reviewed configurations may define structural units/selectors, mandatory edges, source-backed substitutions, conditional applicability, entry rules, conflicts, safety precedence and escalation. Such metadata must refer to the exact locally pinned versions and actual evidence. No customer-specific policy or escalation role is shipped. Unavailable policy provenance blocks completeness instead of inventing authority.

Optional `catalog_mappings` identify a reviewed table unit and column roles such as `warehouse_code`, `manufacturer_code`, `approved_product` and `description`. Identities must resolve to the original source table. Operational quantities remain synthetic.

The operational store pins its catalog identity at creation. After changing reviewed catalog mappings, use a new local state directory to preserve previous records:

```bash
.venv/bin/python scripts/start_demo.py --data-dir data/catalog-demo-v2
```

## Logging and troubleshooting

Monitor the structured event stream from the project directory:

```bash
tail -F logs/app.log
```

Records contain UTC timestamps, levels, request/session IDs, process IDs, event names, stage durations and redacted metadata. Query fingerprints and evidence IDs are used instead of raw questions, prompts or answers. Exception frame chains exclude locals/source lines; outer HTTP failures suppress arbitrary message text. Default rotation is 5 MiB with five backups. Process stdout/stderr logs and raw per-request artifacts are also local and ignored by Git.

Useful settings, set before startup:

```bash
LOCAL_RAG_LOG_LEVEL=INFO LOCAL_RAG_LOG_MAX_BYTES=10485760 \
  .venv/bin/python scripts/start_demo.py
```

| Symptom | Action / meaning |
| --- | --- |
| Port occupied | Choose `--api-port` and `--ui-port`; do not launch a duplicate backend on an occupied port |
| Empty corpus / setup required | Register embedding assets, upload a document, finish indexing and explicitly activate it |
| Local model manifest missing | Run `scripts/register_models.py` against existing complete model directories |
| LM Studio model already loaded | Unload the unrelated model from memory, leave its server active, then retry |
| BM25 fallback notice | Semantic retrieval was unavailable; coverage may be narrower and safety checks still apply |
| Candidate rejected or skipped | Inspect independent checks and source-policy reasons; primary excerpts remain separate |
| Token budget exceeded | Reduce scope or adjust bounded settings; silent truncation is not used |
| Index or source identity changed | Rebuild/review the affected generation; do not edit preserved source snapshots |
| Proposal expired or evidence changed | Prepare and review a new proposal; do not reuse an old approval |

## Testing and evaluation

Run the public test suite:

```bash
LOCAL_RAG_LOG_RUN_KIND=test .venv/bin/python scripts/run_tests.py
```

Optionally save a new **private local** test record:

```bash
LOCAL_RAG_LOG_RUN_KIND=test .venv/bin/python scripts/run_tests.py \
  --output artifacts/tests/my-run.json
```

Tests use synthetic fixtures, temporary databases and model doubles. They cover empty startup/UI rendering, first PDF/DOCX ingestion, indexing/publication, local model registration, retrieval invariants, private reference policies, catalog provenance, generation-worker execution, resource sampling, logging privacy and source-only publication checks. Model-double success is not a measurement of LLM answer quality. See [verification notes](docs/VERIFICATION.md) for what was actually checked for this export.

No original evaluation questions, expected answers or historical scores are distributed. To evaluate your own corpus, keep your annotation dataset in ignored `data/evaluation/questions.json`. Each question has a `question_id`, exact `question` text and `evidence_targets`; a target has `target_id`, role `primary` or `dependency`, and selectors such as `document_id`, `pages_any`, `section_ids`, `procedure_ids`, `table_ids`, `needles_all` and `needles_any`.

Run your private annotated comparison only after preparing those labels and models:

```bash
.venv/bin/python scripts/rag_validate.py evaluate \
  --extractive-only --output artifacts/my-evaluation
```

The evaluator records dataset identity and evidence coverage. It does not turn retrieval hit rates into factual accuracy, safety certification or independent evaluation. Independently held-out questions and human source review remain necessary for quality assessment.

## Publish the code to GitHub

Start a **new repository from this source-only folder**. No prior `.git` history is included. The allowlist-based `.gitignore` keeps local data, populated configurations, models, secrets, logs and artifacts out of ordinary staging.

Check the clean folder before running the application:

```bash
python3 scripts/check_public_repo.py --filesystem
```

After the application has created private files, initialize Git and check the actual staged files instead:

```bash
git init -b main
git add .
python3 scripts/check_public_repo.py
git diff --cached --stat
git diff --cached --name-only
```

The checker inspects Git index contents, not merely the working files. Stop and resolve any finding before committing. It is an additional publication guard, not a universal detector of personal data or secrets. Do not use `git add -f` to override the exclusions.

When the checks pass:

```bash
git commit -m "Add local RAG application and interface"
```

Create an empty repository named `local-agentic-rag` on GitHub. Replace `YOUR_USERNAME` with your GitHub account name, then run:

```bash
git remote add origin https://github.com/YOUR_USERNAME/local-agentic-rag.git
git push -u origin main
```

These commands publish only after you run them. The export preparation does not create a remote repository or push anything. Select a license appropriate for the code before granting reuse rights; this export does not add one on your behalf.

## Limitations and production work

This is a local prototype. The backend has no production authentication or tenant isolation and should remain bound to loopback. Persistent session IDs are not security credentials. Raw local diagnostics may contain private source text even though the central log is redacted.

Model execution is optimized for sequential operation on constrained Apple Silicon hardware. Cold-start latency can be substantial. No benchmark from a private corpus is claimed for a fresh clone, and no new real-model benchmark was run while preparing this export.

Production work includes independent factual support and broader completeness validation, expert-reviewed authority configuration, held-out multilingual evaluation, model/license review, authenticated access, authorization, encrypted storage, retention policies, durable job infrastructure, backups and resource/load testing. Real inventory or CMMS integration would require separately designed authorization and auditing; the included tools remain simulated.
