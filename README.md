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

## Updated architecture — A11 hybrid captioning

![A11 hybrid audio captioning architecture](docs/architecture/a11-hybrid-architecture.png)

The mono 16 kHz waveform branches into full-recording BEATs analysis and Silero VAD speech segmentation. Whisper, WavLM and Wav2Vec2 analyse speech intervals. Confidence-filtered late fusion aggregates their outputs and VAD intervals into structured JSON evidence. A10 builds a deterministic factual template; Llama receives both the template and structured evidence. A lexical coverage check accepts complete captions, repairs missing transcription when it is the only detected omission, or returns A10 on other omissions or generation failure.

| Model | Role | Integration requirement |
|---|---|---|
| Silero VAD | Speech/non-speech segmentation | Trusted adapter and local weights |
| BEATs | Multi-label environmental recognition, 200 FSD50K categories | Team checkpoint, exact classifier source, label order and validated thresholds |
| WavLM | Estimated age group and gender-related voice labels | Team dual-head model and checkpoint |
| Wav2Vec2 | Estimated vocal expression | Team CREMA-D classifier and checkpoint |
| Whisper | French/English transcription | Local processor/model and adapter |
| Llama 3.1 8B | Template-guided caption, semantic context and textual tone | Ollama preferred; local Transformers alternative |

BEATs retains raw-amplitude FP32 inference and 10-second framing/tiling. The proposed production pipeline analyses the full audio to retain overlapping sounds. PANNs, YAMNet and previous captioning experiments remain preserved at their historical paths and are not production dependencies. [Historical architecture notes](docs/architecture/current.md); [previous research plan](docs/architecture/previous_README.md).

To regenerate this diagram from the repository root:

```powershell
python -m pip install matplotlib
python scripts/generate_architecture.py
```

## Evidence-based late fusion and hybrid generation

Validate timestamps, dimensions and finite scores; apply per-class or explicitly configured confidence thresholds; retain contradictory class evidence as ambiguous; omit failed outputs with warnings. VAD absence is unknown speech status, not evidence of silence.

1. **A10 template:** preserve available transcription, sound labels and aggregated vocal estimates using the original `factual_caption()` function.
2. **Template-guided generation:** provide the template and compact JSON evidence to Llama as untrusted data. Generate `caption`, `text_context` and `textual_tone`.
3. **Coverage verification:** check the presence of required transcript and label information using normalized lexical matching.
4. **Automatic transcript repair:** when the only detected omission is the transcript, append the original Whisper transcription and recheck coverage.
5. **Deterministic fallback:** return A10 when other required evidence is missing, repair fails or generation fails after bounded retry. Semantic context and textual tone are unavailable in this fallback.

The original A0 baseline and completed ablation results are preserved. JSON validity and lexical coverage do not establish semantic correctness. The existing `generated_unverified` status is retained for accepted or repaired Llama outputs. Voice attributes and expression are uncertain model estimates, not verified personal attributes or internal emotional states. The system does not identify people or perform speaker diarization.

## Datasets
FSD50K supports environmental sound recognition; Common Voice supports age-group/gender-label experiments; CREMA-D supports acted vocal-emotion recognition. Prior documentation discusses AVA-Speech, Clotho and speech-in-scene evaluation plans. Dataset versions, splits and exact evaluation manifests must accompany model contributions. Datasets are not bundled.

## Reported experimental results
The following are **user-reported component evaluations**, not independently reproduced or verified in this checkout. The supplied notebooks and pinned checkpoint repository revisions are included; correspondence between the newer BEATs evaluation and published checkpoint still needs its evaluation manifest. The table below concerns component evaluations only. The original ablation study is reported separately; A11 quantitative evaluation is pending.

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

## Caption generation experiments

| Configuration | Description | Status |
|---|---|---|
| A0 | Original multimodal Llama generation | Original ablation evaluated |
| A10 | Deterministic factual template | Original ablation evaluated |
| A11 | Template-guided Llama, lexical verification, transcript repair and A10 fallback | Implemented; quantitative evaluation pending |

The original study produced 300 outputs across 10 configurations and 30 test recordings. A11 is a subsequent development motivated by these results. Existing experiments are preserved under `ablation_study/`. The initial A11 implementation passed 12 compatibility tests and three synthetic smoke checks before the transcript-repair extension. A real English recording subsequently demonstrated successful transcript repair with semantic context and textual tone retained. These checks do not establish population-level accuracy or superiority over other systems. Evaluation on previously inspected test recordings is exploratory; independent confirmation is needed.

## Repository layout
```text
app.py / config.py        Flask factory and deployment configuration
src/                      preprocessing, pipeline, registry, profiler, engine
  models/                 trained-model adapters and Llama backend
  fusion/                 evidence, prompts, schema validation, caption generation
    hybrid_caption.py     A11 template-guided prompt and lexical coverage checks
    reference_caption.py  Reference aggregation, prompts and original A10 template
    caption_generator.py  Generation, transcript repair and fallback orchestration
    reference_bridge.py   Application evidence to reference report conversion
api/                      routes, bounded jobs, upload validation
static/ / templates/      responsive scientific dashboard
configs/                  inference configuration template
checkpoints/              documentation; weights remain local and ignored
notebooks/                preserved experiments plus training/evaluation slots
results/                  preserved results plus model/comparison/benchmark slots
scripts/                  environment verification and real benchmarking
  generate_architecture.py A11 diagram generator (PNG and SVG)
ablation_study/           Original frozen ablation experiments and results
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
python -m waitress --listen=127.0.0.1:5000 --call app:create_app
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
Pending: optimized BEATs thresholds and evaluation manifest, exact environment parity, consented real-audio parity tests, Whisper batching equivalence, hardware memory tuning, controlled A11 caption evaluation, fallback/repair rates, bilingual coverage and model-specific semantic faithfulness checks. CREMA-D performance is not proof of French-domain accuracy. VAD does not separate overlapping sources. Confidence scores are not calibrated probabilities. Prompts reduce instruction-following risk but cannot prove faithfulness. CDN assets should be vendored for a fully offline defense. Shared deployment needs authentication and an external queue/scheduler.

## Scientific references
- [BEATs paper](https://arxiv.org/abs/2212.09058) and [Microsoft implementation](https://github.com/microsoft/unilm/tree/master/beats)
- [WavLM](https://arxiv.org/abs/2110.13900)
- [wav2vec 2.0](https://arxiv.org/abs/2006.11477)
- [Whisper](https://github.com/openai/whisper)
- [Silero VAD](https://github.com/snakers4/silero-vad)
- [Llama 3.1 8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
- [FSD50K](https://zenodo.org/records/4060432), [Common Voice](https://commonvoice.mozilla.org/), [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D), [Clotho](https://zenodo.org/records/4783391)


### Llama caption integration and existing interface
The interface retains its original design and all model result sections. Above them, A11 generates an evidence-guided description with transcript repair and deterministic fallback. Input language is detected automatically by Whisper; the interface and caption remain English. Regenerate Caption reuses the extracted acoustic evidence.

The Llama JSON contract is `caption`, `text_context`, `textual_tone`; `semantic_context` remains a compatibility alias in API results. Strict JSON validation, bounded retry and private diagnostic logging are enabled. Restart Flask after a code/configuration update. See [Llama verification notes](docs/interface_testing.md#llama-production-migration).


## Production architecture and research baselines
Llama 3.1 8B remains the production language model within A11 for semantic context, textual tone and enriched caption generation. Structured evidence is aggregated and confidence-filtered **before** the Llama request. BEATs analyses the full recording, including sounds overlapping speech. The final output is one coherent descriptive paragraph plus structured JSON; the existing detailed interface sections remain available.

Qwen2.5 is retained exclusively for independent experiments and is not invoked by normal analysis or caption regeneration. Experiment A compares the full proposed system against Whisper transcription plus Qwen. Experiment B sends identical structured multimodal evidence to Llama and Qwen. No overall superiority is established; see [comparison protocol](results/comparisons/README.md).

Kaggle is used for datasets and training, Hugging Face for trained checkpoint distribution, and GitHub for source code, notebooks and documentation. Historical notebooks, `legacy/`, the historical architecture images and `docs/architecture/previous_README.md` may still describe Qwen-based architectures; they are archived scientific work, not the current production specification.

Current installation and measured integration checks are documented in [Llama verification](docs/llama_verification.md). Historical Qwen tests are not evidence of Llama quality.


### Match the supplied integration script's captions
The production `llama.prompt_profile` is `integration_script`. The caption-only functions from the supplied `audio_captioning_final.py` are preserved in `src/fusion/reference_caption.py`: compact evidence digest, duration-weighted age-group range, majority voice/emotion estimates, original few-shot examples, prompt and historical deterministic style correction. A11 adds the original A10 template and uses lexical verification instead of the previous reference style rewriting. `reference_bridge.py` maps the application's validated evidence into that report format. Examples guide style; the actual recording's evidence supplies the generated answer.

The interface layout and model checkpoints are unchanged. Complete validated voice/emotion distributions are retained for this aggregation; the existing confidence-filtered detail sections still show their original scores. `caption_raw` records the LLM paragraph before possible transcript repair for accepted or repaired outputs. Ollama uses `llama3.1:8b`, JSON mode, no streaming, temperature 0, context 4096 and timeout 900 seconds. `max_tokens: null` omits `num_predict`, matching the source script; `keep_alive: 30m` preserves residency. The worker remains bounded at 2100 seconds for audio processing plus a possible retry.

The same generation recipe does not guarantee byte-identical captions if acoustic evidence, preprocessing, model version or inference environment differs. Strict schema validation and the application's explicit fallback remain enabled. See [reference-profile verification](docs/reference_caption_verification.md).
