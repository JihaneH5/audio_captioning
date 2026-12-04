# Llama integration verification - 2026-12-04

## Scope
Production uses Llama 3.1 8B through the shared local LLM transport. Qwen is an offline baseline only. The original interface CSS, typography, illustration and detailed model sections are preserved; production labels and the unified caption card use Llama. The supplied architecture image is copied unchanged into the README.

The prior Qwen failure was reproduced as a strict JSON schema mismatch (`text_context` versus `semantic_context`). Canonical output now uses `caption`, `text_context`, `textual_tone`; a compatibility alias is returned after validation. Invalid output is not accepted as a successful caption.

## Evidence handling
Detailed model evidence retains timestamps and all accepted estimates. For caption generation only, conflicting age estimates are omitted and segment timestamps are removed, so a language model cannot treat VAD intervals as different identified people. Speech-duplicating Human_voice is omitted from background prompt evidence. The generated paragraph remains an unverified interpretation, not factual ground truth.

## Software verification
Full suite: 49 passed in 29.61 seconds. After adding the conflicting-age regression, the affected Qwen/shared-LLM, Llama, fusion and pipeline suites passed: 20 tests in 10.14 seconds. Node WAV encoder: 2 passed. JavaScript syntax and Git whitespace checks passed.

## Real inference protocol
Two locally generated Windows speech-synthesis recordings (English and French) exercise the actual trained adapters, Flask API and separate inference process. These are integration fixtures, not human recordings or evaluation data. No mocked predictions are used. Runtime evidence and audio remain private/ignored and are not published.

The machine is CPU-only with 32 GB RAM. Ollama reported Llama resident size approximately 5.58 GB and zero VRAM allocation; this is not peak total process memory. Acoustic models are persistent (`low_memory=false`). The first Llama request starts with the model unloaded; caption regeneration reuses evidence and the resident LLM. Different-language recording timings must not be interpreted as a controlled speedup comparison.

## Limitations
No retraining, checkpoint changes, dataset evaluation, matched legacy benchmark or superiority claim. The optimized BEATs threshold artifact is absent from the inspected local files and Hugging Face listing; the existing unvalidated-global-threshold warning is retained. Natural multilingual recordings, overlapping environmental events, GPU memory and caption accuracy require broader evaluation.

## Measured integration runs

| Fixture | Duration | Total | Llama | Whisper | RTF |
|---|---:|---:|---:|---:|---:|
| english | 7.13 s | 182.20 s | 113.48 s | 36.43 s | 25.560 |
| french | 7.96 s | 127.35 s | 76.87 s | 41.18 s | 15.992 |

All seven stages completed for both fixtures; context and tone were non-empty, and generation used no factual fallback. English caption regeneration took 44.01 s with `reused_evidence=true`. These initial runs preceded the final conflicting-age prompt filter; final prompt verification is recorded below. They are observed integration timings, not a quality benchmark or matched cold/warm full-pipeline speedup.

## Final caption prompt verification

- English evidence, final prompt: 61.43 s, validated generated JSON, no fallback.
- French evidence, final prompt: 59.29 s, validated generated JSON, no fallback.
- Two-second synthetic silence: 11.45 s; VAD and BEATs completed, speech-dependent models and Llama skipped, explicit factual fallback. No scene was invented.

Final English and French captions were inspected as single natural paragraphs. The inconsistent English age claims were absent after prompt evidence filtering. Both had contextual summaries and textual tone. Short fixtures yielded two-sentence paragraphs; no padding or hardcoded example caption was added. This verifies execution and schema behavior, not semantic accuracy. The final prompt was tested on saved real extracted evidence; the full API run above verified all six models and regeneration.
