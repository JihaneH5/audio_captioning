# Ablation of an enriched English audio-captioning system

**Experimental status:** 30 / 30 pilot outputs recorded; 0 missing. This report must not be described as a completed study while any outputs are missing.

## Objective and design

The study examines the contribution of environmental, speaker, vocal-expression and transcript evidence to late-fusion captions. A0 combines Silero VAD, BEATs, WavLM, Wav2Vec2, Whisper-small and Llama 3.1 8B. Nine paired alternatives remove individual components, remove confidence filtering, replace the language model, replace generation with a factual template, or use a transcript-only baseline. No training is performed.

## Dataset and annotation methodology

Thirty independent test recordings comprise 8 speech-only, 6 sound-only, 10 speech/sound mixtures and 6 difficult mixtures. Five separate tuning recordings precede evaluation. LibriSpeech test-clean provides aligned human/book transcripts; ESC-10 provides human environmental labels. Speakers and original Freesound sources are not reused. FSD50K development source IDs are excluded. Full-clip RMS SNR is +10 dB for ordinary mixtures and -5 or 0 dB for difficult mixtures with two environmental components. Files are mono 16 kHz PCM16, 5–12 seconds. The manifest records source URLs, licenses, hashes and transformations. Constructed reference captions and perceptual audibility await human verification. Demographic attributes and emotional expression have no verified labels.

## Configuration and reproducibility

The supplied original integration script is retained byte-for-byte. Its prompt, few-shot examples, JSON parser, preprocessing, aggregation and caption rewriting are reused. BEATs uses full audio, CPU FP32 and the original 0.3 global threshold; Whisper uses the small checkpoint. Ollama uses temperature 0, a 4096-token context, JSON mode, no streaming and a 900-second timeout. Acoustic adapters use CPU, batch size one. Raw predictions are cached before filtering. The frozen configuration records dataset, implementation, checkpoint and Ollama model hashes. Test data are not used to select thresholds.

## Variants

| ID | Intervention |
|---|---|
| A0 | Complete system |
| A1 | No BEATs evidence |
| A2 | No WavLM evidence |
| A3 | No Wav2Vec2 evidence |
| A4 | No Whisper evidence |
| A5 | No VAD; rerun full-recording speech branches |
| A6 | No score/confidence-margin filtering; original top-five cap retained |
| A8 | Qwen2.5 3B, identical A0 evidence and messages |
| A10 | Deterministic factual template |
| B1 | Standalone Whisper + Qwen, transcript only |

## Evaluation

All metric definitions and exact matching rules appear in METRICS.md and analyze.py. BLEU, METEOR and ROUGE-L against constructed references are lexical proxies. Coverage averages transcript content-word recall and known sound-label recall. Potential unsupported sound claims use restricted alias rules, not human faithfulness judgments. WER uses independent reference transcripts. Sound precision/F1 are restricted-ontology proxies because source annotations are not exhaustive. Unknown emotion, age and voice-label metrics, CIDEr and human ratings remain unavailable. Generation validity/success and fallback are operational measures, not caption-quality ratings.

## Quantitative observations

| Variant | Coverage proxy | Sound F1 proxy | WER | BLEU | METEOR | ROUGE-L | Flagged sound rate | LLM seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | 0.440 | 0.500 | 0.019 | 0.019 | 0.197 | 0.147 | 0.000 | 86.005 |
| A1 | 0.083 | 0.000 | 0.019 | 0.015 | 0.160 | 0.142 | 0.000 | 40.104 |
| A2 | 0.464 | 0.500 | 0.019 | 0.021 | 0.163 | 0.160 | 0.000 | 45.110 |
| A3 | 0.440 | 0.500 | 0.019 | 0.021 | 0.183 | 0.150 | 0.000 | 47.367 |
| A4 | 0.357 | 0.500 | NA | 0.008 | 0.137 | 0.120 | 0.000 | 40.656 |
| A5 | 0.357 | 0.500 | 0.038 | 0.010 | 0.150 | 0.121 | 0.000 | 50.436 |
| A6 | 0.417 | 0.500 | 0.019 | 0.018 | 0.213 | 0.146 | 0.000 | 44.485 |
| A8 | 0.405 | 0.500 | 0.019 | 0.012 | 0.216 | 0.161 | 0.000 | 37.267 |
| A10 | 0.833 | 0.500 | 0.019 | 0.316 | 0.588 | 0.451 | 0.000 | NA |
| B1 | 0.274 | 0.000 | 0.038 | 0.164 | 0.383 | 0.403 | 0.000 | 12.655 |

Means use available observations only; consult summary.csv for n, median, standard deviation, missing counts and category results. A10 has no LLM latency or stochastic JSON-generation observation. Cached requests are excluded from the uncached latency mean.

## Paired statistical analysis

Each variant is paired with A0 by recording ID. Mean differences and 95% percentile bootstrap intervals use 10,000 resamples, seed 42, and complete pairs only. Category groups are small (6–10 recordings); estimates are exploratory, with no multiple-comparison correction. The stored intervals must not be interpreted as proof of superiority, especially for constructed-reference proxies.

| Variant vs A0 | Coverage mean difference | 95% interval | Pairs |
|---|---:|---|---:|
| A1 | -0.357 | [-1.000, 0.000] | 3 |
| A2 | 0.024 | [0.000, 0.071] | 3 |
| A3 | 0.000 | [0.000, 0.000] | 3 |
| A4 | -0.083 | [-0.143, 0.000] | 3 |
| A5 | -0.083 | [-0.143, 0.000] | 3 |
| A6 | -0.024 | [-0.071, 0.000] | 3 |
| A8 | -0.036 | [-0.071, 0.000] | 3 |
| A10 | 0.393 | [0.000, 0.786] | 3 |
| B1 | -0.167 | [-1.000, 0.286] | 3 |

## Architectural interpretation and LLM comparison

A1–A4 quantify changes in the recorded automatic proxies when the corresponding evidence is unavailable. Lower lexical coverage after removing a transcript is partly built into the metric and does not alone establish worse human captions. A5 also changes segment boundaries and thus acoustic predictions. A6 isolates threshold/margin filtering while retaining the ranking cap and uncertainty wording. A8 compares generators with identical multimodal messages; B1 changes both evidence and generator relative to A0. A10 tests the original factual template without LLM generation. See paired_bootstrap.csv for all available numerical contrasts; comparisons cannot establish verified speaker/emotion accuracy without independent labels.

## Qualitative examples requiring review

- U01 / A0: A voice classified as female, with an estimated age group of twenties to fifties, says that someone screamed and shouted with a lot of noise, possibly causing fear in others. The voice has a vocal expression estimated as angry, and no clear background sound is detected.
  Automatic sound flag: none. This is an inspection candidate, not a human-confirmed error.
- U02 / A0: No speech is detected. It seems there are domestic animals and pets, possibly a dog, and possibly barking in the background.
  Automatic sound flag: none. This is an inspection candidate, not a human-confirmed error.
- U03 / A0: A voice classified as male, with an estimated age group of teens to thirties, says that a hat with golden bells was worn by someone. The voice sounds uncertain, and no clear background sound is detected.
  Automatic sound flag: none. This is an inspection candidate, not a human-confirmed error.
- U01 / A1: A voice classified as female says that someone screamed and shouted with a lot of noise, possibly causing fear in others. The voice has a vocal expression estimated as angry, and possibly people with an estimated age group of twenties to fifties to fifties are speaking.
  Automatic sound flag: none. This is an inspection candidate, not a human-confirmed error.
- U02 / A1: No speech is detected.
  Automatic sound flag: none. This is an inspection candidate, not a human-confirmed error.

## Limitations and final assessment

This small controlled corpus does not represent real-world conversational diversity. Known source-ID separation reduces fine-tuning contamination but cannot rule out foundation-model pretraining overlap or undocumented training. Constructed references favor transcript copying and are not perceptual caption ground truth. Mixture audibility, emotion/identity estimates and apparent hallucinations require human review. The original caption rewriter can repeat an age-range suffix; this behavior is intentionally preserved rather than silently repaired in one condition. CPU latency includes possible loading and retries; cached acoustic timings do not constitute independent end-to-end reruns. Blinded forms are provided but no human ratings are fabricated. The available results support an exploratory comparison of the documented proxies only; publication-quality claims about faithfulness, fluency or superiority require independent annotation and completed experiments.

## Sources

- LibriSpeech: https://www.openslr.org/12 (CC-BY 4.0).
- ESC-50 / ESC-10: https://github.com/karolpiczak/ESC-50 ; pinned revision and selected-source attribution in manifest.json and licenses/.
- FSD50K: https://zenodo.org/records/4060432 (development ID exclusion only).

Authors: Hajar LAZIZ and Jihane HAMOUCHI. Supervisor: Prof. Mohamed Amine CHADI. Master in Artificial Intelligence, Faculty of Sciences Semlalia, Cadi Ayyad University.
