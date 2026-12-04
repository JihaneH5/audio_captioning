# Integration verification — 2026-12-03

> Historical report. For the current Llama production integration, see [Llama verification](llama_verification.md). The installation limitations below describe the earlier checkout.

## Scope and provenance
The existing remote feature branch at `aed8599` was fast-forwarded before adding the newly supplied notebooks and adapters. Existing Git history, source scaffolds, figures and research files were preserved. The earlier implementation record is retained in `verification_initial_scaffold.md` as a historical record, not a claim about this verification run.

Three notebooks were inspected as source data, not executed. `docs/notebook_provenance.json` records original and published SHA-256 values. One embedded audio output was removed from the BEATs publication copy. The other notebooks and the local legacy integration script are byte-identical to their supplied originals.

## Software checks
`python -m pytest -q`: **36 passed in 40.98 seconds** using Python 3.11.9 with isolated test dependencies and host PyTorch. This includes real spawned worker/API lifecycle checks, queue, timeout, retention/deletion, preprocessing, missing checkpoints, evidence filtering, JSON validation, bilingual/cache behavior, notebook provenance and BEATs trailing-window regression.

The initial sandbox run had four Windows named-pipe permission errors; rerunning outside the sandbox resolved them. No tests were weakened to bypass that restriction. Software fixtures remain explicitly labelled and are not used by production.

## Scientific limits
Training and dataset evaluations were not rerun. Reported component metrics remain reported metrics, not independently reproduced results. The newer BEATs thresholds/evaluation manifest are absent from the supplied repositories. No numerical claim about full-system accuracy or speedup is made. Consent-based real-recording parity, French-domain validation, full Whisper/Qwen generation and GPU benchmarking remain acceptance work.

The optional inference pins are separate from the application lock. Host PyTorch is CPU-only; this environment cannot validate GPU latency, memory fit or CUDA execution. See the integration guide for local acquisition and strict checkpoint loading.

## Artifact access checks
All three public Hub repository revisions, checkpoint filenames and published LFS SHA-256 identifiers were retrieved. They are recorded in `configs/models.lock.json`, and the explicit downloader verifies each checksum. Large-file transfer attempts stalled with zero checkpoint bytes received through this environment, including a retry without Xet; they were stopped. Additional optional-model library downloads also stalled. Consequently **strict real-checkpoint loading and inference have not been executed here**. This limitation is not represented as a passing model test.

Python compilation, all three frontend JavaScript syntax checks and `git diff --check` passed. No frontend redesign was made in this integration; the prior branch's UI remains intact.

After the final readiness checks, the nine targeted registry/adapter tests passed. Their fixtures explicitly omit real artifact paths so local installations cannot affect software-test results.
