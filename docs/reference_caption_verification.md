# Reference-script caption profile - 2026-12-04

The supplied desktop `audio_captioning_final.py` was read, not executed or overwritten. Its caption-only aggregation, few-shot examples, system prompt and style pass were extracted into `src/fusion/reference_caption.py`; the source SHA-256 is recorded in that module. The bridge maps validated application evidence to the original report format. No weights, training code or private recordings were added.

## Configuration alignment
- Production model remains `llama3.1:8b`, at `http://localhost:11434`.
- JSON mode, no streaming, temperature 0 and context 4096 match the script.
- `max_tokens: null` omits `num_predict`, matching the source request instead of truncating at 256 tokens.
- LLM read timeout: 900 seconds. Worker deadline: 2100 seconds, including audio analysis and a possible retry.
- The application retains `keep_alive: 30m` for model residency, strict schema validation and explicit fallback.
- Full validated age/gender/emotion distributions feed the reference aggregation; existing UI scores remain confidence-filtered.
- The original age method uses duration-weighted distributions and a 20th-to-80th percentile group interval. All estimates remain uncertain, not verified personal attributes.

## Real application check
A 7.13-second English Windows speech-synthesis fixture was submitted through the real Flask API and inference process, with the installed trained acoustic models and Llama. All seven stages completed. Generation succeeded without fallback, with non-empty semantic context and textual tone. Total inference was 233.28 seconds; Llama was 161.59 seconds on CPU. These are integration timings, not model-quality metrics or an optimization comparison.

The generated paragraph described testing an audio description application, a voice classified as male, an estimated thirties-to-forties age interval, estimated neutral vocal expression and no clear background sound. No example caption was hardcoded as a result. The original LLM output is retained in `caption_raw` for inspection.

## Small correction to the original style pass
The live result exposed an original regex defect: replacing just the first age in an existing range repeated its suffix (`thirties to forties to forties`). The regex now consumes the complete range. A regression test verifies that it occurs once and that a second style pass is idempotent. The corrected deterministic pass was applied to the actual saved LLM output; a second LLM request was unnecessary.

The interface styling and checkpoint paths are unchanged. Identical generation settings do not promise identical text when acoustic inputs/evidence, checkpoint versions or the inference environment differ. The reference profile includes more prompt examples, so latency can differ from the prior compact prompt.

## Software checks
Full regression suite: **53 passed in 35.59 seconds**. Coverage includes exact reference Ollama options, original few-shot message count, duration-weighted age distribution, immutable input evidence and age-range style idempotence. Git whitespace checks passed.
