# Enriched Audio Captioning

An evidence-based English audio analysis application combining environmental sound recognition, speech analysis and constrained caption generation.

**Authors:** Hajar LAZIZ and Jihane HAMOUCHI
**Supervisor:** Prof. Mohamed Amine CHADI
Master in Artificial Intelligence — Faculty of Sciences Semlalia, Cadi Ayyad University.

## Scientific problem and objectives
A general caption can omit speech content, vocal expression or background sounds. This project investigates whether complementary specialized detectors, confidence filtering and explicit late fusion produce richer descriptions without unsupported claims. Objectives include reproducible preprocessing, inspectable evidence, bilingual output, measured latency and controlled future caption-quality evaluation.

## Current implementation status
The Flask application, isolated inference worker, queue, evidence processing, Llama backends, dashboard and software tests are implemented. Jihane's three training notebooks are now included under `notebooks/training/`, with provenance hashes in `docs/notebook_provenance.json`. Production adapters load her published BEATs, WavLM and Wav2Vec2 checkpoints using strict state-dict matching. Silero and Whisper adapters are also provided. Weights remain on Hugging Face and are downloaded explicitly, never committed to Git.

The optimized BEATs per-class thresholds and newer evaluation manifest are still missing. The configured global threshold is clearly identified as unvalidated. Checkpoint loading and software verification do not constitute a full caption-quality evaluation. See [current verification](docs/verification.md).

## Updated architecture

![Enriched audio captioning architecture: Silero VAD, BEATs, WavLM, Wav2Vec2, Whisper, Llama 3.1 8B and multimodal fusion](docs/architecture/llama-audio-captioning.png)

Audio → mono 16 kHz → Silero VAD → complementary environmental and speech evidence → confidence-filtered late fusion → Llama 3.1 8B → caption + structured JSON.

| Model | Role | Integration requirement |
|---|---|---|
| Silero VAD | Speech/non-speech segmentation | Trusted adapter and local weights |
| BEATs | Primary multi-label environmental recognition, 200 FSD50K categories | Team checkpoint, exact classifier source, label order and per-class thresholds |
| WavLM | Estimated age group and gender-related voice labels | Exact team dual-head model and checkpoint |
| Wav2Vec2 | Estimated vocal emotion | Team CREMA-D classifier and checkpoint |
| Whisper | French/English transcription | Local processor/model and adapter |
| Llama 3.1 8B | Semantic context, textual tone and enriched caption | Ollama preferred; local Transformers alternative |

BEATs retains raw-amplitude FP32 inference and 10-second framing/tiling. Configure full-audio or VAD-derived non-speech analysis. PANNs, YAMNet and previous captioning experiments remain preserved at their historical paths and are not production dependencies. [Current diagram](docs/architecture/current.md); [previous research plan](docs/architecture/previous_README.md).

## Evidence-based late fusion
Validate timestamps, dimensions and finite scores; apply per-class or explicitly configured confidence thresholds; retain contradictory class evidence as ambiguous; omit failed outputs with warnings. VAD absence is unknown speech status, not evidence of silence. The LLM receives compact JSON as untrusted data and produces context, textual tone and caption in one request. JSON schema validation and one controlled retry precede a deterministic factual fallback. Generated captions are explicitly marked unverified: schema correctness is not factual correctness.

Voice attributes and emotion are uncertain estimates, not verified personal attributes or internal emotional states. The system does not identify people or perform speaker diarization.

## Datasets
FSD50K supports environmental sound recognition; Common Voice supports age-group/gender-label experiments; CREMA-D supports acted vocal-emotion recognition. Prior documentation discusses AVA-Speech, Clotho and speech-in-scene evaluation plans. Dataset versions, splits and exact evaluation manifests must accompany model contributions. Datasets are not bundled.

## Reported experimental results
The following are **user-reported component evaluations**, not independently reproduced or verified in this checkout. The supplied notebooks and pinned checkpoint repository revisions are included; correspondence between the newer BEATs evaluation and published checkpoint still needs its evaluation manifest. No complete-captioning-system quantitative result is claimed.

| Model | Evaluation/task | Metric | Reported score |
|---|---|---|---|
| BEATs | Newer environmental sound evaluation | Test mAP | 65.61% |
| BEATs | Newer environmental sound evaluation | Optimized Micro-F1 | 67.22% |
| BEATs | Newer environmental sound evaluation | Optimized Macro-F1 | 59.99% |
| WavLM | Age-group classification | Macro-F1 | 74.22% |
| WavLM | Gender-label classification | Macro-F1 | 99.03% |
| Wav2Vec2 | Emotion recognition | Accuracy | 73.67% |
| Wav2Vec2 | Emotion recognition | Macro-F1 | 73.82% |

The **earlier BEATs notebook** separately reported **67.60% evaluation mAP**. Do not merge this with the newer 65.61% test mAP: checkpoint and protocol correspondence has not been established here. Validation-selected thresholds must not be presented as test-set optimization.

## Repository layout
```text
app.py / config.py        Flask factory and deployment configuration
src/                      preprocessing, pipeline, registry, profiler, engine
  models/                 trained-model adapters and Llama backend
  fusion/                 evidence, prompts, schema validation, caption generation
api/                      routes, bounded jobs, upload validation
static/ / templates/      responsive scientific dashboard
configs/                  inference configuration template
checkpoints/              documentation; weights remain local and ignored
notebooks/                preserved experiments plus training/evaluation slots
results/                  preserved results plus model/comparison/benchmark slots
scripts/                  environment verification and real benchmarking
samples/                  local evaluation-recording instructions
tests/                    software tests, including real worker lifecycle
docs/                     architecture, integration contracts, verification
legacy/                   preserved standalone baseline; provenance documentation
runtime/                  ignored uploads; outputs/cache directories
models/ / pipeline/ / app/ preserved original contributor scaffolds
```

## Installation and Python environment
Use Python 3.11 from the repository root. Production application dependencies exclude TensorFlow and optional model frameworks.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
python scripts/check_environment.py
python -m pytest -q
```

Linux/macOS activation: `source .venv/bin/activate`. For application-only deployment use `requirements.txt`. Optional `requirements-models.txt` provides a starting inference environment for the baseline's PyTorch/Transformers APIs; exact model compatibility and CUDA wheels must be verified against the contributor's exports. It is not a validated model environment until parity tests pass. Direct application pins are explicit. `requirements-lock-windows-py311.txt` records the tested Windows/Python 3.11 application and development environment, including transitive dependencies; install it with `python -m pip install -r requirements-lock-windows-py311.txt`. It excludes optional model frameworks.

## Checkpoint integration
Published trained models:
- [BEATs / FSD50K](https://huggingface.co/Jihanechi/beats-fsd50k-run)
- [WavLM / Common Voice](https://huggingface.co/Jihanechi/agegender-wavlm-commonvoice)
- [Wav2Vec2 / CREMA-D](https://huggingface.co/Jihanechi/emotion-wav2vec2-cremad)

```text
python -m pip install -r requirements-models.txt
python scripts/download_models.py --models beats wavlm wav2vec2 --beats-source
python scripts/download_models.py --models whisper
python scripts/verify_models.py
```

The script pins all Hub revisions in `configs/models.lock.json`, downloads only the selected inference checkpoints, and writes local SHA-256 manifests. BEATs source is checked out at the exact commit used in the notebook. Silero weights ship with its installed package. No downloads happen during an audio request.

Follow [integration_guide.md](docs/integration_guide.md) and [model_contracts.md](docs/model_contracts.md). Place local artifacts under `checkpoints/<model>/`, configure trusted adapter factories and checkpoint/source version hashes, and supply validated thresholds. No arbitrary model upload or Python execution endpoint exists. Missing artifacts are shown in the UI and `/api/models`.

## Ollama setup
Install [Ollama](https://ollama.com), then run:
```text
ollama pull llama3.1:8b
ollama serve
```
If the desktop service is already running, do not start a second server. Default backend is localhost:11434, keep-alive 30 minutes, deterministic decoding, reference-script generation options (temperature 0, context 4096, no explicit num_predict) and a 900-second request timeout. JSON schema and keep-alive follow the [Ollama chat API](https://docs.ollama.com/api/chat). For the local Transformers alternative see the integration guide and [Llama model card](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct).

## Launch

The test interface now adapts the supplied `Main.dc.html` design, with microphone recording, WAV/FLAC import, actual API progress and English evidence-based results. The test interface fixes input and output to English; the API retains bilingual support. See the [step-by-step interface launch and testing guide](docs/interface_testing.md). Open it through Flask, not by double-clicking the original HTML file.

```text
python app.py
```
Open http://127.0.0.1:5000. Waitress runs one web process with threads and one dedicated inference child. Do not enable a reloader or run multiple web workers against this runtime. Default deployment is local, single-user and unauthenticated; add authenticated ownership before exposing it publicly. The OS runtime lock prevents accidental duplicate engines in the same directory.

## REST API
| Method | Endpoint | Behavior |
|---|---|---|
| GET | `/` | Dashboard |
| POST | `/api/analyze` | multipart `audio`, `input_language`, `output_language`; returns 202 and job ID |
| GET | `/api/jobs/<id>` | Real state, stages and available timings |
| GET | `/api/results/<id>` | Completed caption, evidence and performance; otherwise 409 |
| POST | `/api/caption/<id>` | JSON `{"output_language":"en"}` or `fr`; queues regeneration using stored evidence |
| GET | `/api/models` | Worker-reported availability/residency |
| GET | `/api/health` | Worker liveness; does not imply model readiness |
| DELETE | `/api/jobs/<id>` | Delete audio/results and purge worker cache |

Input language accepts `auto`, `en` or `fr`; output accepts `en` or `fr`. The web interface uses automatic input detection and English output. Stage/model keys use `llama`, not `qwen`. Results include `caption`, `text_context`, `textual_tone`, and the compatibility alias `semantic_context`.

WAV and FLAC only; MP3 is disabled until a suitable bounded decoder is configured. Defaults: 30 MB multipart request, 120 seconds audio, four admitted jobs, one active inference, 2100-second worker timeout, one-hour job retention, 15-minute evidence cache. Invalid input returns structured errors; full queue returns 429; unknown IDs return 404. Session deletion conservatively resets the worker and can interrupt another active job. Upload filenames never become filesystem paths.

## Latency and memory strategy
Persistent mode caches model/processor instances per inference worker; optional warm-up loads configured models. Configurable batches preserve segment order/timestamps. Low-memory mode unloads between stages; choose device placement and batch sizes from measured hardware limits. BEATs remains FP32. New adapter interfaces consume in-memory arrays without per-request subprocesses or NPY/NPZ intermediates; the unchanged local baseline retains its subprocess fallback.

Evidence cache keys include audio SHA-256, input language, checkpoint/source versions, model configurations, thresholds and preprocessing. Caption language is excluded. Incomplete evidence is not cached. Cache and job data expire, and DELETE purges private evidence. No GPU speedup or memory-fit guarantee is claimed without actual model validation.

## Tests and benchmarks
```text
python -m pytest -q
python scripts/benchmark.py path/to/consented.wav --runs 10
```
Tests use explicitly identified software fixtures only. Benchmarks refuse missing models and report real cold/warm latency, median/P95, stage timings, RTF, cache behavior and PyTorch GPU peak memory. See [matched baseline comparison protocol](docs/benchmarking.md). Ollama GPU memory requires external telemetry. No model latency results have been fabricated.

## Screenshots
`docs/screenshots/` is reserved for actual verified application screenshots. No synthetic results or invented model predictions are used for screenshots.

## Limitations and future work
Pending: optimized BEATs thresholds and evaluation manifest, exact environment parity, consented real-audio parity tests, Whisper batching equivalence, hardware memory tuning, controlled end-to-end caption evaluation and model-specific semantic faithfulness checks. CREMA-D performance is not proof of French-domain accuracy. VAD does not separate overlapping sources. Confidence scores are not calibrated probabilities. Prompts reduce instruction-following risk but cannot prove faithfulness. CDN assets should be vendored for a fully offline defense. Shared deployment needs authentication and an external queue/scheduler.

## Scientific references
- [BEATs paper](https://arxiv.org/abs/2212.09058) and [Microsoft implementation](https://github.com/microsoft/unilm/tree/master/beats)
- [WavLM](https://arxiv.org/abs/2110.13900)
- [wav2vec 2.0](https://arxiv.org/abs/2006.11477)
- [Whisper](https://github.com/openai/whisper)
- [Silero VAD](https://github.com/snakers4/silero-vad)
- [Llama 3.1 8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
- [FSD50K](https://zenodo.org/records/4060432), [Common Voice](https://commonvoice.mozilla.org/), [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D), [Clotho](https://zenodo.org/records/4783391)


### Llama caption integration and existing interface
The interface retains its original design and all model result sections. Above them, Llama generates one enriched paragraph from the available evidence. Input language is detected automatically by Whisper; the interface and caption remain English. Regenerate Caption reuses the extracted acoustic evidence.

The Llama JSON contract is `caption`, `text_context`, `textual_tone`; `semantic_context` remains a compatibility alias in API results. Strict JSON validation, bounded retry and private diagnostic logging are enabled. Restart Flask after a code/configuration update. See [Llama verification notes](docs/interface_testing.md#llama-production-migration).


## Production architecture and research baselines
Llama 3.1 8B is the production model for semantic context, textual tone and enriched caption generation. Structured evidence is aggregated and confidence-filtered **before** the Llama request. BEATs analyses the full recording, including sounds overlapping speech. The final output is one coherent descriptive paragraph plus structured JSON; the existing detailed interface sections remain available.

Qwen2.5 is retained exclusively for independent experiments and is not invoked by normal analysis or caption regeneration. Experiment A compares the full proposed system against Whisper transcription plus Qwen. Experiment B sends identical structured multimodal evidence to Llama and Qwen. Neither experiment has measured superiority; see [comparison protocol](results/comparisons/README.md).

Kaggle is used for datasets and training, Hugging Face for trained checkpoint distribution, and GitHub for source code, notebooks and documentation. Historical notebooks, `legacy/`, the previous architecture image and `docs/architecture/previous_README.md` may still describe Qwen-based architectures; they are archived scientific work, not the current production specification.

Current installation and measured integration checks are documented in [Llama verification](docs/llama_verification.md). Historical Qwen tests are not evidence of Llama quality.


### Match the supplied integration script's captions
The production `llama.prompt_profile` is `integration_script`. The caption-only functions from the supplied `audio_captioning_final.py` are preserved in `src/fusion/reference_caption.py`: compact evidence digest, duration-weighted age-group range, majority voice/emotion estimates, original few-shot examples, prompt and deterministic style correction. `reference_bridge.py` maps the application's validated evidence into that report format. Examples guide style; the actual recording's evidence supplies the generated answer.

The interface layout and model checkpoints are unchanged. Complete validated voice/emotion distributions are retained for this aggregation; the existing confidence-filtered detail sections still show their original scores. `caption_raw` records the LLM paragraph before the reference style correction. Ollama uses `llama3.1:8b`, JSON mode, no streaming, temperature 0, context 4096 and timeout 900 seconds. `max_tokens: null` omits `num_predict`, matching the source script; `keep_alive: 30m` preserves residency. The worker remains bounded at 2100 seconds for audio processing plus a possible retry.

The same generation recipe does not guarantee byte-identical captions if acoustic evidence, preprocessing, model version or inference environment differs. Strict schema validation and the application's explicit fallback remain enabled. See [reference-profile verification](docs/reference_caption_verification.md).


### Bounded CPU inference concurrency
`execution.audio_workers` controls simultaneous acoustic model stages (1–4), and `execution.torch_threads` controls PyTorch CPU threads per operation. The worker restores this CPU budget after Silero loads, because Silero sets PyTorch to one thread at import. VAD finishes before the speech-dependent models; Llama waits for all acoustic evidence. Low-memory mode or configured CUDA execution forces a single acoustic worker. Model loading is serialized for safe checkpoint handling; loaded instances are reused. One audio job remains active at a time.

For a matched local comparison, run `python scripts/benchmark_concurrency.py path/to/audio.wav`. It preloads the same real models, clears evidence caches, compares sequential and bounded parallel CPU settings and checks evidence consistency. It measures **acoustic inference only**, not Llama or full application latency. No LLM output is mocked. Parallel per-stage durations overlap and must not be added to estimate total wall time.

On the tested CPU, the default is `audio_workers: 1`, `torch_threads: 4`: this was faster than two concurrent models. To evaluate concurrency on another machine, set `audio_workers: 2`, `torch_threads: 2`, then benchmark before retaining that setting. See [measured CPU optimization](docs/cpu_optimization.md). Llama settings and the reference caption profile are unchanged.
