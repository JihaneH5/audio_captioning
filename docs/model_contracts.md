# Model integration contracts

## Shared interface
Implement `src.models.base.ModelAdapter`: `load()`, `predict(segments, language)`, `health_check()`, `unload()`. Configure `factory` as `trusted_python_module:Adapter`. This is administrator-controlled configuration, never an upload or API argument. Missing implementations/checkpoints raise `ModelNotAvailable`. Do not substitute random predictions or randomly initialized heads.

`load()` loads a checkpoint and processor once, uses strict state-dict matching, moves to `config['device']`, calls `eval()` and sets `loaded=True`. Keep `load()` idempotent. `unload()` must remove every model, processor and tensor reference and set `loaded=False`. No routine CUDA cache flushes or global garbage collection. The registry owns one adapter per model in one worker. The worker wraps prediction in `torch.inference_mode()`.

`predict()` receives a list of `{samples: numpy.float32[time], start: float, end: float}` with mono 16 kHz audio and absolute seconds, plus `language` equal to `en` or `fr`. Preserve count, timestamps and order. Return only JSON-compatible finite values; no tensors. Batch internally, respecting configured batch size. For a deliberately skipped segment return `{start, end, status: 'skipped'}`. Never concatenate unrelated regions into one temporal interval.

| Adapter | Input transform and output | Required artifact |
|---|---|---|
| Silero VAD | Receives one full waveform. Returns sorted, nonoverlapping `{start,end}` speech intervals in seconds, possibly `[]`. Baseline threshold .5, minimum speech 250 ms, silence 200 ms, padding 30 ms. | Locally provisioned Silero weights and version; installed Silero package |
| BEATs | Notebook-matched soxr HQ resampling, then framed/tiled to 160,000 samples. No peak normalization; FP32 only. Return `{start,end,scores:{label: sigmoid_score}}`, exactly 200 FSD50K labels. | `best.pt`: `model`, `beats_cfg`, `labels`; matching Microsoft BEATs source and team classification head; validation thresholds |
| WavLM | Raw speech chunks <=5 s. Adapter must reproduce trim at 30 dB, reject <1 s/silent, peak scale .95, center crop/repeat to 5 s, PCM16 roundtrip, mean/std normalization (epsilon 1e-7). Return `{start,end,age:{label:score},gender:{label:score}}`. | `agegender_wavlm_commonvoice_best.pt`: `model`, `age_classes`, `gender_classes`, `model_name`; original learned layer-weighting and dual heads |
| Wav2Vec2 | Raw speech chunks <=3 s; skip <.5 s; center crop, normalize by sqrt(var+1e-7), zero pad to 3 s. Return `{start,end,scores:{label:score}}`. | Checkpoint `model_state_dict`, `labels`; exact labels angry/disgust/fear/happy/neutral/sad and original classifier config |
| Whisper | Raw speech chunks <=28 s; processor returns features and attention masks. Return `{start,end,text}`. Fixed language, transcription task, deterministic decoding. | Local processor, tokenizer, model and generation config; record model revision |
| Llama 3.1 8B | Compact filtered JSON evidence and bilingual system instruction; returns caption, text_context and textual_tone strings. | Ollama `llama3.1:8b`, or local Transformers directory |

BEATs per-class `thresholds` is a label-to-number map covering all 200 labels; an empty map uses the explicit configured global threshold. The template uses an unvalidated .5 global threshold until validation-selected per-class thresholds are supplied. Do not interpret either default as a tuned evaluation result. Scores and thresholds must lie in [0,1].

`health_check()` reports `ready` only after successful loading, otherwise `not_loaded` or `unavailable`, without exposing local secrets. CPU is supported. Auto placement resolves CUDA availability in the inference process. Use explicit `cpu` for memory-heavy models where necessary. `low_memory=true` unloads acoustic adapters after each stage; persistent mode retains them. Configure Llama's Ollama server memory independently.

`version` must identify the checkpoint **SHA-256 plus preprocessing/source revision**. Update it whenever any weights, tokenizer, labels or source change and restart the service. Do not change checkpoint files in place during a running job. Cache keys include all model settings and versions, input language, preprocessing and thresholds; output language is excluded.

## Evidence and caption safety
The pipeline validates model rows before exposing them to fusion. Confidence gating retains contradictory accepted labels explicitly as ambiguous, rather than choosing a verified personal attribute. Missing VAD means unknown speech, never proof of silence. Missing or failed stages are warnings. The LLM receives filtered evidence, not model files or executable content. Transcripts are untrusted data. Structured JSON validation checks format, **not semantic truth**; captions are marked `generated_unverified`. Deterministic fallback reports supported sound labels and VAD status. Human review remains necessary.
