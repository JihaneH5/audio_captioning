# Measured CPU inference optimization - 2026-12-04

## Finding
Silero VAD's installed `model.py` calls `torch.set_num_threads(1)` at import. Previously that process-wide limit remained in effect for BEATs, WavLM, Wav2Vec2 and Whisper. The pipeline now restores the configured thread budget after VAD and before other acoustic inference.

## Real comparison
Same 7.13-second synthetic English recording, installed checkpoints, CPU, model instances and preprocessing. Models were preloaded once; evidence cache was cleared each run. Llama was deliberately not called: `extract_only=True` returns explicitly scoped acoustic evidence, not a fake caption. This measures acoustic wall time, not full-system latency or model loading. The first run includes first-inference effects; these are a small integration sample, not a statistically controlled benchmark.

| Model workers | PyTorch threads | Acoustic wall time |
|---:|---:|---:|
| 1 | 1 | 76.33 s |
| 1 | 4 | 26.56 s |
| 2 | 2 | 33.10 s |
| 1 | 4 (repeat) | 23.48 s |

The fastest tested setting is therefore the default: one model worker, four PyTorch threads. Two concurrent models are supported but were slower than that setting on this CPU. Nothing here establishes that four simultaneous models would improve latency. Existing Llama settings and prompt are untouched; its generation remains an additional cost.

Compared with the single-thread run, all evidence keys, categorical labels, row ordering and transcription stayed identical. The largest absolute numeric difference was 0.00000406, below the predetermined 0.0001 tolerance. No new prediction values or benchmark results were fabricated.

## Scheduling and safeguards
- VAD completes before the speech-dependent models.
- A bounded CPU thread pool optionally runs Whisper, BEATs, WavLM and Wav2Vec2 concurrently, longest branch first.
- Llama waits for all acoustic branches; one audio job remains active per inference worker.
- Registry loading/unloading/status use a lock, so checkpoint loading stays serialized and model copies are not duplicated.
- CUDA placement and low-memory mode force serial acoustic execution.
- Events report actual start/completion; overlapping stage durations are not additive.
- Detailed evidence ordering remains deterministic, and a failed branch does not discard valid independent evidence.

## Verification and reproduction
55 Python tests passed in 34.96 seconds, including real worker lifecycle tests and explicitly labelled software fixtures proving overlapping execution and LLM dependency ordering. Python compilation, JavaScript syntax and Git whitespace checks passed. Actual installed-model runs above checked numeric and categorical consistency.

Run `python scripts/benchmark_concurrency.py path/to/consented.wav`. Output defaults to ignored `runtime/outputs/concurrency.json`. It records actual timings and rejects model failures or changed evidence outside tolerance. Test additional recordings/hardware before treating the measurements as a general performance guarantee.
