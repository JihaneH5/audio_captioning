# Independent research comparisons

Qwen2.5 is not a production dependency. Install it only to run these offline experiments.

- **A: system comparison.** Proposed full structured evidence + Llama 3.1 8B versus the identical recording's Whisper transcript + Qwen2.5 3B. This changes both evidence and LLM; it cannot isolate the contribution of either alone.
- **B: fusion comparison.** Identical filtered multimodal evidence, prompt, output language and generation budget, with Llama versus Qwen.

Run `python scripts/compare_models.py runtime/outputs/analysis.json --experiment B` (or A). Inputs are downloaded API results; outputs default to private ignored runtime storage. Models run sequentially and are unloaded between conditions. Record checkpoint revisions, audio hashes, label thresholds, hardware, model digests and decoding configuration. Counterbalance model order for timing research; the convenience script's fixed order is not a controlled benchmark. Use blinded human evaluation or declared caption metrics against real reference annotations. No comparative scores have been measured or claimed.

The script measures generation only. A full system latency comparison must separately include the appropriate acoustic pipeline costs; reusing an evidence file does not measure those costs. Never commit private audio, transcripts or per-recording results without authorization.
