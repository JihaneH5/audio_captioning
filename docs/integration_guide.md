# Contributor integration guide

## Ownership
Hajar's branch provides orchestration, API, UI, contracts, configuration, tests and documentation. At the user's explicit request, Jihane's supplied notebooks and checkpoint adapters are included in this integration. Training is not rerun. Existing `models/`, `notebooks/`, `pipeline/`, `app/`, figures and Git history are preserved. PANNs and YAMNet remain historical experiment scaffolds in their original locations; they are not imported by production.

## Integrate one model
1. Work on your own feature branch and retain the original training implementation. Add a trusted adapter module, for example `models/beats/integration.py`, subclassing `ModelAdapter`. Existing `src/models/*.py` adapters now load the supplied model formats; missing local artifacts raise `ModelNotAvailable`.
2. Place local weights in `checkpoints/<model>/`; weights and private audio are ignored by Git. Use `torch.load(..., weights_only=True)` where compatible. Never deserialize an untrusted pickle. Provide checkpoint SHA-256, source revision, label order, training/evaluation split and preprocessing metadata.
3. Copy `configs/inference.example.json` to `configs/inference.local.json` and set `CAPTION_CONFIG` in `.env`. Set the model's `factory`, `checkpoint`, `version` (checkpoint hash plus source revision), `device`, `batch_size`, and thresholds. Set BEATs FP32 and preserve 10-second tiling. `factory` is Python code execution by a trusted administrator; never expose it over HTTP.
4. Implement load/predict/health/unload exactly as described in [model_contracts.md](model_contracts.md). Preserve original trained architectures; do not approximate the WavLM heads or BEATs classifier.
5. Compare a real reference recording against the unchanged baseline with the same checkpoint, hardware, preprocessing and thresholds. Check scores, accepted labels, timestamps, transcription and caption evidence; record tolerances before enabling batching or changed precision.
6. Run `python scripts/check_environment.py`, `python -m pytest -q` and your model-specific equivalence tests. No model-specific parity test can pass without actual artifacts.
7. Start `python app.py`. Verify `/api/models`, upload a consented WAV/FLAC and inspect warnings/evidence. Only then enable persistent mode or increase batch size based on measured memory.

## Llama
Install Ollama and run `ollama pull llama3.1:8b`, then keep the service running locally. Configuration sets `keep_alive`, generation limit, JSON schema and request timeout. One request produces context, textual tone and caption; malformed output is retried once. Transformers alternative: install optional model dependencies, set `llama.backend` to `transformers` and `llama.local_path` to the complete locally downloaded Llama 3.1 8B-Instruct directory. The alternative intentionally defaults to CPU FP32; benchmark its memory before use.

## Deployment and privacy
Run **one** `python app.py` process (Waitress threads); the factory creates one dedicated inference child. An OS-held runtime lock prevents a second process using the same runtime directory. Do not use Flask reloader or multiple Gunicorn workers. Multiple hosts/runtimes require an external shared queue and GPU scheduler, not this local deployment.

The default binds to 127.0.0.1 and has no public-user authentication. Job UUIDs are bearer capabilities in this single-user research application. Add authenticated ownership and TLS before a shared deployment. Uploads remain in ignored runtime storage; results and evidence cache are memory-only. Jobs expire after configured retention; evidence expires independently. DELETE removes audio/results and resets the worker to purge all cached evidence. This conservative reset also interrupts another active job, which is explicitly marked failed. A restart removes stale uploads. Protect the runtime directory with your OS account permissions; this is not encrypted storage.

MP3 is disabled: convert locally to WAV/FLAC or add and validate a bounded decoder before advertising support. Frontend chart/waveform libraries use versioned public CDN URLs; native audio, evidence text and measured values still work if the CDN is unavailable. Vendor them locally for fully offline presentation.

## Published artifacts and remaining handoff
The three trained repositories and upstream dependencies are revision-pinned in `configs/models.lock.json`. Run the download commands in the README. The script stores weights and digest manifests in ignored `checkpoints/` subdirectories; Microsoft source is installed in ignored `third_party/unilm` at the notebook's exact commit.

The supplied notebooks are under `notebooks/training/`. Their source hashes and publication hashes are recorded. The BEATs notebook's embedded audio output was removed from the Git copy; code and scientific outputs are retained. Desktop originals are unchanged. The original local integration script and dependency/configuration files are now preserved under `legacy/` with publication explicitly authorized.

Still required for scientific reproducibility: all 200 validation-selected BEATs thresholds, the newer 65.61% test evaluation manifest and exact checkpoint mapping, dataset versions/split manifests, and consented reference recordings for numerical parity tests. A global .5 threshold is an unvalidated configuration default, not an optimized result.

## Model-specific implementation
WavLM reconstructs the notebook's weighted hidden-layer pooling with both 256-unit heads and strict state matching. Its backbone config is downloaded separately at a pinned revision, without downloading redundant pretrained weights. The original architecture class is preserved in `src/models/wavlm_architecture.py`; production initialization uses config-only construction to avoid network calls.

BEATs imports the notebook's actual tagger definition in `src/models/beats_architecture.py`. Inference runs in eval mode and FP32; training-only augmentation is disabled by eval mode. Ten-second windows tile short recordings and skip trailing sub-second windows. Wav2Vec2 uses the exact six-label ordering and normalization/padding transform. Whisper defaults to batch size one pending batch parity validation. Keep `low_memory=true` until memory use is measured.

## Reference caption profile
The default `llama.prompt_profile=integration_script` preserves the supplied final script's few-shot prompt and style pass. `max_tokens=null` intentionally omits Ollama num_predict; timeout is 900 seconds. Complete classifier distributions are retained solely for the original aggregation, without changing the displayed threshold-filtered fields. See [verification](reference_caption_verification.md).
