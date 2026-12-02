# Public export verification

Verified on 2026-12-02 using an existing Python 3.12.5 environment on Darwin arm64. No dependencies were installed, models downloaded or real model inference performed during export preparation. The working application was not edited.

## Automated checks

The public suite completed **90 tests, 0 failures, 0 errors and 0 skips**. Measured runner time, including discovery, was **3.818 seconds**. This is test-run duration, not answer-generation latency.

| Test module | Tests passed | Main coverage |
| --- | ---: | --- |
| `tests.integration.test_empty_workspace` | 11 | Empty API/UI, first PDF/DOCX indexing, explicit activation and version CAS |
| `tests.integration.test_model_runtime` | 4 | Actual generation-worker execution with synthetic evidence/model doubles |
| `tests.unit.test_catalog_selection` | 4 | Reviewed catalog row selection and exact row provenance |
| `tests.unit.test_model_registration` | 11 | Offline asset registration, identity and changed-asset checks |
| `tests.unit.test_neutral_configuration` | 5 | Generic identifiers, source ownership hints and authority boundaries |
| `tests.unit.test_observability` | 18 | Structured logging, correlation, privacy, rotation and concurrency |
| `tests.unit.test_public_repo` | 9 | Publication allowlist, actual Git index, secret/path rejection |
| `tests.unit.test_reference_configuration` | 15 | Private policies, dependencies, conflicts, substitutions and safe abstention |
| `tests.unit.test_resources` | 4 | Read-only model-host RSS sampling and cleanup |
| `tests.unit.test_retrieval_guards` | 9 | RRF, query normalization, version bounds and instruction safety |

Fixtures are original, tiny synthetic records generated inside tests. No source PDFs, annotated questions, production records or historical model outputs are bundled. Tests exercise real pdfplumber extraction, SQLite, BM25 and Chroma indexing where applicable; embedding/tokenization and LLM inference use explicit doubles. Synthetic successful responses do not demonstrate real multilingual model quality.

All **98 Python files** parsed. Help entry points for the launcher, API, model registration, document CLI and RAG CLI exited successfully. A static local-import audit found no remaining references to omitted experiment helpers. The model pipeline execution tests cover the previously missing resource-sampler dependency.

## Live launcher smoke check

A clean temporary copy containing only source/configuration templates was launched on two unused loopback ports. It had no documents, indexes, model registrations or operational database before launch.

| Check | Observed result |
| --- | --- |
| FastAPI `/health` | HTTP 200; `corpus_ready=false`, `generation_id=unconfigured` |
| Streamlit `/_stcore/health` | HTTP 200 |
| Startup through both health endpoints | 2.928 seconds |
| Document question with candidate enabled | Setup abstention, no fabricated citations or model loading |
| Simulated inventory search | Empty result, no source catalog invented |
| Document administration | Empty library available |
| Shutdown | Launcher exit code 0; only its own child services stopped |

Streamlit's AppTest additionally rendered the conversation and document-administration views against a temporary backend without exceptions. This verifies initial UI behavior, not exhaustive browser or accessibility testing.

## Source-only publication checks

The release is assembled from an explicit file allowlist. It contains no previous Git history, local environment, source documents, downloaded model assets, populated private configuration, execution artifacts, log files or databases.

A throwaway Git repository was used to verify ordinary staging. Nine synthetic private-file probes covering documents, databases, logs, artifacts, populated configuration, environment variables, model files and a virtual environment stayed untracked. All intended source files, including `src/local_rag/models/`, were staged. The publication checker also inspected actual index blobs. No commit, remote creation or push was performed.

Use `python3 scripts/check_public_repo.py --filesystem` on the clean export. Once runtime files exist, use ordinary staging followed by `python3 scripts/check_public_repo.py` to inspect the exact proposed commit. Pattern checks supplement review; they cannot guarantee detection of every confidential fact.

## Export adaptations

- Neutral Python package, application labels, commands and documentation.
- Empty-workspace API/UI startup, honest setup abstention and first-document indexing/activation.
- Existing local model registration by reference, with asset identity checks and no duplicate downloads.
- Private reviewed reference rules and catalog mappings instead of bundled source-specific policies or part identities.
- Generic identifier parsing; unknown or unmapped parts remain blocked by the operational store.
- Standalone resource sampler without a dependency on excluded experimental scripts.
- Correct zero-based table-row selection converted to one-based source provenance.
- Deny-by-default Git exclusions and an index-aware publication checker.

Document activation does not establish safety authority. Procedural responses remain restricted; missing policy/evidence does not become an invented rule or operational permission. Candidate generation remains separately labeled and subject to the existing categories of validation. Simulated writes retain payload/session/evidence binding and explicit approval.

## Not verified by this export check

- A fresh dependency installation or portability beyond the recorded macOS ARM64 environment.
- Actual BGE/Qwen inference, real-model memory use, answer latency or answer quality in a new corpus.
- Customer-specific reference/catalog configuration, which is deliberately absent.
- Independent factual correctness, general procedure completeness, safety certification or production readiness.
- Full browser interaction, concurrent load, production authentication or real inventory/CMMS integrations.

The public synthetic suite is separate from tests and evaluations that require private data. No private benchmark scores are claimed or transferred to this export.
