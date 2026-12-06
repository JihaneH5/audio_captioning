# Ablation of an enriched English audio-captioning system

**Experimental status:** 50 / 50 tuning outputs recorded; 0 missing. This report must not be described as a completed study while any outputs are missing.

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
| A0 | 0.313 | 0.333 | 0.251 | 0.016 | 0.196 | 0.155 | 0.000 | 122.401 |
| A1 | 0.099 | 0.000 | 0.251 | 0.013 | 0.175 | 0.149 | 0.000 | 54.182 |
| A2 | 0.315 | 0.333 | 0.251 | 0.017 | 0.166 | 0.163 | 0.000 | 47.121 |
| A3 | 0.302 | 0.333 | 0.251 | 0.018 | 0.182 | 0.151 | 0.000 | 49.758 |
| A4 | 0.238 | 0.333 | NA | 0.008 | 0.144 | 0.137 | 0.000 | 39.432 |
| A5 | 0.252 | 0.333 | 0.228 | 0.010 | 0.168 | 0.133 | 0.000 | 51.639 |
| A6 | 0.299 | 0.556 | 0.251 | 0.015 | 0.202 | 0.149 | 0.000 | 55.276 |
| A8 | 0.291 | 0.333 | 0.251 | 0.010 | 0.193 | 0.145 | 0.000 | 53.664 |
| A10 | 0.699 | 0.333 | 0.251 | 0.287 | 0.546 | 0.417 | 0.000 | NA |
| B1 | 0.187 | 0.000 | 0.228 | 0.105 | 0.271 | 0.290 | 0.000 | 15.635 |

Means use available observations only; consult summary.csv for n, median, standard deviation, missing counts and category results. A10 has no LLM latency or stochastic JSON-generation observation. Cached requests are excluded from the uncached latency mean.

## Paired statistical analysis

Each variant is paired with A0 by recording ID. Mean differences and 95% percentile bootstrap intervals use 10,000 resamples, seed 42, and complete pairs only. Category groups are small (6–10 recordings); estimates are exploratory, with no multiple-comparison correction. The stored intervals must not be interpreted as proof of superiority, especially for constructed-reference proxies.

| Variant vs A0 | Coverage mean difference | 95% interval | Pairs |
|---|---:|---|---:|
| A1 | -0.214 | [-0.614, 0.000] | 5 |
| A2 | 0.002 | [-0.037, 0.043] | 5 |
| A3 | -0.011 | [-0.033, 0.000] | 5 |
| A4 | -0.075 | [-0.129, -0.021] | 5 |
| A5 | -0.061 | [-0.111, -0.011] | 5 |
| A6 | -0.014 | [-0.043, 0.000] | 5 |
| A8 | -0.021 | [-0.050, 0.000] | 5 |
| A10 | 0.386 | [0.079, 0.693] | 5 |
| B1 | -0.126 | [-0.580, 0.211] | 5 |

## Architectural interpretation and LLM comparison

A1–A4 quantify changes in the recorded automatic proxies when the corresponding evidence is unavailable. Lower lexical coverage after removing a transcript is partly built into the metric and does not alone establish worse human captions. A5 also changes segment boundaries and thus acoustic predictions. A6 isolates threshold/margin filtering while retaining the ranking cap and uncertainty wording. A8 compares generators with identical multimodal messages; B1 changes both evidence and generator relative to A0. A10 tests the original factual template without LLM generation. See paired_bootstrap.csv for all available numerical contrasts; comparisons cannot establish verified speaker/emotion accuracy without independent labels.

## Qualitative examples requiring review

- U01 / A0: A voice classified as female, with an estimated age group of twenties to fifties, says that someone screamed and shouted with a lot of noise, possibly causing fear in others. The voice has a vocal expression estimated as angry, and no clear background sound is detected.
  Automatic sound flag: none. This is an inspection candidate, not a human-confirmed error.
- U02 / A0: No speech is detected. It seems there are domestic animals and pets, possibly a dog, and possibly barking in the background.
  Automatic sound flag: none. This is an inspection candidate, not a human-confirmed error.
- U03 / A0: A voice classified as male, with an estimated age group of teens to thirties, says that a hat with golden bells was worn by someone. The voice sounds uncertain, and no clear background sound is detected.
  Automatic sound flag: none. This is an inspection candidate, not a human-confirmed error.
- U04 / A0: A voice, possibly classified as female, possibly with an estimated age group of twenties to forties to forties, says they've seen someone before and asks questions. The voice may has a vocal expression estimated as happy, and no clear background sound is detected.
  Automatic sound flag: none. This is an inspection candidate, not a human-confirmed error.
- U05 / A0: A voice classified as female, with an estimated age group of thirties to fifties, says that her remark pleases someone, but she soon corrects them. The voice has a vocal expression estimated as happy, and no clear background sound is detected.
  Automatic sound flag: none. This is an inspection candidate, not a human-confirmed error.

## Limitations and final assessment

This small controlled corpus does not represent real-world conversational diversity. Known source-ID separation reduces fine-tuning contamination but cannot rule out foundation-model pretraining overlap or undocumented training. Constructed references favor transcript copying and are not perceptual caption ground truth. Mixture audibility, emotion/identity estimates and apparent hallucinations require human review. The original caption rewriter can repeat an age-range suffix; this behavior is intentionally preserved rather than silently repaired in one condition. Variants execute in fixed blocks rather than randomized timing order. CPU latency includes possible loading, cache-state and thermal effects and retries; cached acoustic timings do not constitute independent end-to-end reruns. These timings are operational observations, not a controlled superiority benchmark. Blinded forms are provided but no human ratings are fabricated. The available results support an exploratory comparison of the documented proxies only; publication-quality claims about faithfulness, fluency or superiority require independent annotation and completed experiments.

## Sources

- LibriSpeech: https://www.openslr.org/12 (CC-BY 4.0).
- ESC-50 / ESC-10: https://github.com/karolpiczak/ESC-50 ; pinned revision and selected-source attribution in manifest.json and licenses/.
- FSD50K: https://zenodo.org/records/4060432 (development ID exclusion only).

Authors: Hajar LAZIZ and Jihane HAMOUCHI. Supervisor: Prof. Mohamed Amine CHADI. Master in Artificial Intelligence, Faculty of Sciences Semlalia, Cadi Ayyad University.
