# Audio Captioning AI

### Intelligent Audio Understanding and Caption Generation Using Generative AI

**Project — Generative Artificial Intelligence**

## 1. Project Overview

Audio Captioning AI is a multimodal artificial intelligence project designed to analyze audio recordings and automatically generate meaningful natural-language descriptions.

The system combines voice activity detection, speech recognition, speech emotion recognition, voice-based age and gender estimation, environmental sound tagging and generative audio-language models to produce detailed, context-aware captions.

Unlike traditional audio captioning systems that generate a single general description, this project tests whether **specialized, fine-tuned models** can enrich the output of a general captioner with verifiable acoustic and contextual information (who speaks, what is said, how, and in which sound environment).

## 2. Project Objectives

- Detect speech and non-speech segments in audio recordings.
- Transcribe spoken content into text.
- Recognize emotions expressed through speech (6 classes).
- Estimate speaker age group (6 classes) and voice-based gender from speech.
- Tag environmental and background sounds (200 FSD50K classes).
- Generate automatic audio captions using pretrained generative models.
- Combine the outputs of the specialized models into enriched audio descriptions.
- Measure, with controlled ablations, which combination of modules actually improves the captions (see Section 9).

## 3. System Architecture

![Audio Captioning AI system architecture](docs/audio_captioning_updated.png)

The pipeline has three parallel branches that meet in an evidence builder:

1. **Speech branch** — runs only on the speech segments found by Silero VAD: Whisper (transcript, language), a multi-task HuBERT model (age group + gender) and a fine-tuned Wav2Vec2 model (emotion).
2. **Sound branch** — runs on the full audio in 5-second windows: fine-tuned PANNs CNN14 and/or YAMNet produce multi-label FSD50K tags, aggregated over windows.
3. **Captioning branch** — a general captioner (CLAPCap, Qwen2-Audio or Audio Flamingo 3) processes the original audio and gives a base caption.

### 3.1 What changed compared with the first version

| Topic         | First version                                     | This version                                                                                                                                                            |
| ------------- | ------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| VAD           | Detection only                                    | Also **gates** the speech models: they never see non-speech segments, and the speech ratio and timeline go to the evidence builder                                      |
| Age / gender  | One Wav2Vec2 model, age regression (MAE in years) | One **multi-task model** (shared backbone, two heads), age as **6 ordered groups**, fine-tuned on Common Voice. HuBERT-base selected after comparing WavLM and Wav2Vec2 |
| Emotion       | emotion2vec                                       | **Wav2Vec2-base fine-tuned on CREMA-D** with a speaker-independent split. emotion2vec is kept as an optional baseline                                                   |
| Sound tagging | PANNs _or_ YAMNet, generic AudioSet classes       | Both fine-tuned on **FSD50K (200 classes)** with one shared protocol (16 kHz, 5 s, same splits), plus an optional ensemble                                              |
| Fusion        | Implicit                                          | Explicit **evidence JSON with confidence gating**, then one of three fusion modes (template, prompt injection, LLM rewrite)                                             |
| Evaluation    | Caption metrics only                              | Caption metrics on Clotho **plus** an attribute-level benchmark on speech-in-scene mixtures (Section 6.2)                                                               |

### 3.2 Stage details

| Stage             | Input                                                | Output                                                                                |
| ----------------- | ---------------------------------------------------- | ------------------------------------------------------------------------------------- |
| Preprocessing     | Any audio file                                       | Mono, 16 kHz waveform, per-clip normalisation                                         |
| Silero VAD        | Waveform                                             | Speech segments with timestamps, speech ratio                                         |
| Whisper           | Speech segments                                      | Transcript with language                                                              |
| HuBERT age/gender | Speech segments cut to at most 5 s (training length) | Age group and gender with probabilities, averaged over segments, weighted by duration |
| Wav2Vec2 emotion  | Speech segments cut to at most 3 s (training length) | Emotion with probabilities, per segment and aggregated                                |
| PANNs / YAMNet    | Full audio, 5 s windows                              | Top-k FSD50K tags above a threshold, max or mean over windows                         |
| Base captioner    | Full audio                                           | Base caption                                                                          |
| Evidence builder  | All of the above                                     | JSON, with low-confidence or unreliable fields removed                                |
| Fusion            | Evidence JSON, base caption                          | Final caption and structured JSON                                                     |

### 3.3 Evidence JSON (example)

```json
{
  "duration_s": 12.4,
  "speech_ratio": 0.62,
  "transcript": { "text": "...", "language": "en" },
  "speaker": {
    "gender": "female",
    "gender_p": 0.97,
    "age_group": "thirties",
    "age_p": 0.61
  },
  "emotion": { "label": "sad", "p": 0.58 },
  "sounds": [
    { "tag": "Rain", "score": 0.81 },
    { "tag": "Door", "score": 0.44 }
  ],
  "base_caption": "A woman talks while rain falls outside.",
  "dropped": ["emotion (p below threshold)"]
}
```

### 3.4 Gating rules (initial values, to be tuned on validation data)

- Skip all speech models when VAD finds less than 1 s of speech.
- Drop a prediction when its top probability is below its threshold. Initial thresholds are 0.5 for emotion, 0.5 for age group and 0.8 for gender.
- Report age as a group (for example "in their thirties"), never as an exact age. Merge adjacent groups when probabilities are close.
- Report only sound tags above the tagging threshold, at most k per caption.

### 3.5 Fusion modes

| Mode             | How it works                                                                   | Works with                           |
| ---------------- | ------------------------------------------------------------------------------ | ------------------------------------ |
| Template         | Rule-based sentence built from the evidence JSON, appended to the base caption | All captioners                       |
| Prompt injection | The evidence is written into the text prompt of the audio-language model       | Qwen2-Audio, Audio Flamingo 3        |
| LLM rewrite      | A text LLM merges the base caption and the evidence into one caption           | All captioners, required for CLAPCap |

CLAPCap builds the caption from an audio prefix and has no text prompt, so for it the evidence can only be added after generation.

## 4. Models and Technologies

| Model                                      | Task                                    | Framework              | Status                                     |
| ------------------------------------------ | --------------------------------------- | ---------------------- | ------------------------------------------ |
| Silero VAD                                 | Voice Activity Detection                | PyTorch                | Pretrained, thresholds tuned               |
| Whisper                                    | Automatic Speech Recognition            | PyTorch                | Pretrained, size to be compared            |
| HuBERT-base (`facebook/hubert-base-ls960`) | Age group + gender, multi-task          | PyTorch / Transformers | Fine-tuned on Common Voice, **selected**   |
| WavLM-base-plus, Wav2Vec2-base             | Age group + gender                      | PyTorch / Transformers | Fine-tuned, compared with HuBERT           |
| Wav2Vec2-base (`facebook/wav2vec2-base`)   | Speech emotion recognition              | PyTorch / Transformers | Fine-tuned on CREMA-D                      |
| emotion2vec                                | Speech emotion recognition              | PyTorch / FunASR       | Optional baseline                          |
| PANNs CNN14                                | Environmental sound tagging             | PyTorch                | Fine-tuned on FSD50K (notebooks ready)     |
| YAMNet                                     | Environmental sound tagging             | TensorFlow (tf-keras)  | Fine-tuned on FSD50K (notebooks ready)     |
| CLAPCap                                    | Automatic Audio Captioning              | PyTorch                | Pretrained, optional fine-tuning on Clotho |
| Qwen2-Audio                                | Audio understanding and text generation | Transformers           | Pretrained                                 |
| Audio Flamingo 3                           | Advanced audio-language understanding   | PyTorch                | Pretrained                                 |

The final captioning model is selected from the experiments in Section 9 and the available computational resources.

Age and gender predictions are estimates inferred from voice characteristics and should not be interpreted as verified personal attributes. Emotion predictions describe how a voice sounds, not what a person feels.

## 5. Datasets

Datasets are stored externally and are not uploaded to this repository.

| Dataset                                                       | Used for                                  | Setup                                                                                                                                                                                                                                                                                                                                                                                                                          |
| ------------------------------------------------------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| AVA-Speech                                                    | Silero VAD tuning and evaluation          | Speech activity labels                                                                                                                                                                                                                                                                                                                                                                                                         |
| Common Voice / FLEURS                                         | Whisper evaluation                        | Transcription                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Common Voice (Kaggle `mozillaorg/common-voice`, `cv-valid-*`) | Age group + gender                        | Clips with age and gender labels, converted from mp3 to 16 kHz mono wav, silence trimmed at 30 dB, clips under 1 s dropped, longer clips cut to the central 5 s, shorter clips repeated up to 5 s. 6 age groups: teens, twenties, thirties, forties, fifties, sixties_plus. Balanced per group (gender × age) with caps of 3000 / 400 / 400 for train / val / test. Result: 34,504 clips (train 31,535, val 1,484, test 1,485) |
| CREMA-D                                                       | Emotion                                   | 6 emotions (angry, disgust, fear, happy, neutral, sad). **Speaker-independent split** by actor ID, 91 actors: train 5,153, val 1,142, test 1,147 clips                                                                                                                                                                                                                                                                         |
| RAVDESS                                                       | Out-of-domain emotion test (optional)     | Zero-shot check of the CREMA-D model                                                                                                                                                                                                                                                                                                                                                                                           |
| FSD50K (16 kHz version)                                       | PANNs / YAMNet fine-tuning and evaluation | 200 classes, multi-label. Official split: 36,796 train, 4,170 val, 10,231 test. Test set used only for the final evaluation                                                                                                                                                                                                                                                                                                    |
| Clotho v2.1                                                   | Audio captioning evaluation               | Caption generation and evaluation                                                                                                                                                                                                                                                                                                                                                                                              |
| Speech-in-scene mixtures (to be built)                        | Attribute-level caption evaluation        | Section 6.2                                                                                                                                                                                                                                                                                                                                                                                                                    |

Common Voice age and gender labels are self-declared. The balancing means the test set is not representative of the real age distribution.

## 6. Model Training and Evaluation

### 6.1 Methodology

1. Dataset exploration and audio preprocessing.
2. Pretrained model loading and baseline evaluation.
3. Transfer learning and fine-tuning.
4. Validation and hyperparameter selection on the validation split only.
5. Final evaluation on an independent test set, never used for tuning.
6. Model checkpoint saving.
7. Integration into the audio captioning pipeline.

Training recipes already implemented:

| Model          | Recipe                                                                                                                                                                                                                                                                                                   |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Age/gender     | Backbone fine-tuned with a learnable weighted sum of all hidden layers, mean pooling over time, two MLP heads (256 hidden units). 5 epochs, learning rate 3e-5 for the backbone and 1e-3 for the heads, class-weighted cross-entropy, light gain and noise augmentation, feature encoder frozen, seed 42 |
| Emotion        | Wav2Vec2ForSequenceClassification, 3 s random crops, noise augmentation (SNR 5 to 20 dB, white or low-pass), learning rate 3e-5 for the backbone and 1e-3 for the head, up to 8 epochs with early stopping, best epoch by validation macro-F1                                                            |
| PANNs / YAMNet | Baseline evaluation, then 3 head-only epochs and up to 5 fine-tuning epochs, BatchNorm frozen, best checkpoint by validation mAP, resumable runs. A smoke mode checks the whole chain before the full run                                                                                                |

### 6.2 Evaluation metrics

| Task                              | Metrics                                                                                                                                                                     |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Voice Activity Detection          | Precision, Recall, F1-score                                                                                                                                                 |
| Speech Recognition                | WER, CER                                                                                                                                                                    |
| Emotion Recognition               | Accuracy, Macro-F1, confusion matrix                                                                                                                                        |
| Age group estimation              | Accuracy, Macro-F1, within ±1 group, MAE in group steps                                                                                                                     |
| Voice-based Gender Classification | Accuracy, Macro-F1                                                                                                                                                          |
| Sound Tagging                     | mAP (classes without positives in the split are excluded), macro-F1, Precision, Recall. Baselines are compared on the AudioSet classes shared with FSD50K through their MID |
| Audio Captioning (Clotho)         | BLEU, METEOR, SPIDEr, FENSE                                                                                                                                                 |
| Audio Captioning (attributes)     | Attribute hit-rate per attribute (speech content, gender, age group, emotion, sound tags), hallucination rate, human rating                                                 |

**Why an attribute benchmark is needed.** Clotho captions describe sounds and almost never mention who speaks or how. BLEU, SPIDEr or FENSE therefore cannot reward correct speaker or emotion information, and may penalize it. The enriched captions must also be tested on a set where the truth is known. The proposal is to build 300 to 500 mixtures of a CREMA-D or Common Voice utterance with an FSD50K background at several signal-to-noise ratios (0, 10, 20 dB). The ground truth (transcript, gender, age group, emotion, background class) is then known by construction. Use test-split material only, and a few dozen real recordings rated by hand for a reality check.

## 7. Results So Far

### 7.1 Age group and gender (Common Voice test set, 1,485 clips, seed 42)

| Experiment       | Backbone                          | Age acc    | Age macro-F1 | Age ±1 group | Age MAE (groups) | Gender acc | Gender macro-F1 |
| ---------------- | --------------------------------- | ---------- | ------------ | ------------ | ---------------- | ---------- | --------------- |
| `hubert_ft`      | HuBERT-base                       | **0.7636** | **0.7807**   | 0.9354       | **0.3199**       | **0.9933** | **0.9912**      |
| `wav2vec2_ft`    | Wav2Vec2-base                     | 0.7576     | 0.7744       | 0.9253       | 0.3481           | 0.9926     | 0.9903          |
| `wavlm_noclassw` | WavLM-base-plus, no class weights | 0.7340     | 0.7555       | **0.9380**   | 0.3461           | **0.9933** | **0.9912**      |
| `wavlm_ft`       | WavLM-base-plus                   | 0.7226     | 0.7422       | 0.9327       | 0.3609           | 0.9926     | 0.9903          |
| `wavlm_frozen`   | WavLM-base-plus, frozen backbone  | 0.5232     | 0.5402       | 0.8189       | 0.7253           | 0.9825     | 0.9773          |

Reading: fine-tuning the backbone is essential for age (frozen backbone: 52% against 72 to 76%). Gender is solved on this data (about 99%). Age errors are mostly between neighbouring groups (92 to 94% within ±1 group). With a single seed and 1,485 test clips, the 95% interval on an accuracy of about 0.75 is roughly ±2.2 points, so **HuBERT, Wav2Vec2 and WavLM-no-class-weights are not statistically separated**. Experiment E1 below repeats them with several seeds before the choice is final.

### 7.2 Emotion (CREMA-D, speaker-independent test set, 1,147 clips)

Wav2Vec2-base fine-tuned: **accuracy 73.67%, macro-F1 73.82%** (best validation: 73.20% accuracy, 73.09% macro-F1 at epoch 8, so training had not stopped early and more epochs may help).

| Emotion | Precision | Recall | F1    |
| ------- | --------- | ------ | ----- |
| angry   | 0.793     | 0.898  | 0.842 |
| disgust | 0.739     | 0.663  | 0.699 |
| fear    | 0.608     | 0.719  | 0.659 |
| happy   | 0.862     | 0.668  | 0.753 |
| neutral | 0.808     | 0.754  | 0.780 |
| sad     | 0.675     | 0.719  | 0.696 |

CREMA-D is acted English speech, so these numbers are an upper bound for spontaneous speech. The out-of-domain test on RAVDESS (E2) measures that gap.

### 7.3 Sound tagging

The PANNs and YAMNet v2 notebooks (preprocessing, fine-tuning, evaluation, with a shared protocol) are ready. **No full-run results are available yet**, so none are reported here.

## 8. Repository Structure

```
.
├── README.md
├── experiments_grid.csv        # all planned pipeline experiments (Section 9)
├── docs/
│   ├── architecture.png
│   └── architecture.mmd        # Mermaid source of the diagram
└── notebooks/
    ├── age_gender/             # preprocessing + training + experiments (Common Voice)
    ├── emotion/                # CREMA-D speaker-independent training and evaluation
    ├── panns/                  # 01_preprocessing, 02_finetuning, 03_evaluation
    └── yamnet/                 # 01_preprocessing, 02_finetuning, 03_evaluation
```

## 9. Combinations to Test

A full factorial design is too large. The four optional context modules are **T** (transcript), **S** (sound tags, from PANNs, YAMNet or both), **A** (age group and gender) and **E** (emotion). That gives 8 subsets without S, plus 8 subsets with S times 3 tagger choices, so 32 context sets. Times 3 captioners, this is 96 configurations. The staged plan below answers the same questions with 25 configurations, each one building on the winner of the previous phase.

### 9.1 Module-level experiments (before integration)

| ID  | Experiment                     | Combinations                                                                                                                       | Decision                                         |
| --- | ------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| E1  | Age/gender backbone            | {HuBERT, Wav2Vec2, WavLM} × 3 seeds. Then on the best: layers {weighted, last} × pooling {mean, attention}. Optional: ordinal loss | Final backbone, with mean and standard deviation |
| E2  | Emotion backbone               | {Wav2Vec2 (done), HuBERT, WavLM} × 3 seeds, same actor split. Baseline: emotion2vec zero-shot. Out-of-domain: test on RAVDESS      | Final emotion model, generalization gap          |
| E3  | Sound tagger                   | {PANNs baseline, PANNs FT, YAMNet baseline, YAMNet FT, average of PANNs-FT and YAMNet-FT}. Optional: PANNs at 16 kHz vs 32 kHz     | S\* (best tagger)                                |
| E4  | VAD                            | Threshold {0.3, 0.5, 0.7} × minimum speech duration {100, 250, 500 ms}                                                             | Segmentation setting                             |
| E5  | Whisper                        | Size {base, small, medium, large-v3} × {with VAD segmentation, without}                                                            | ASR setting                                      |
| E6  | Window aggregation for tagging | Window {5 s} × hop {5 s, 2.5 s} × pooling {max, mean} on 15 to 30 s Clotho clips                                                   | Aggregation rule                                 |

### 9.2 Pipeline experiments

Reference captioner for phases 2 to 5 is Qwen2-Audio (it accepts a text prompt, so every context can be injected). S\* is the best tagger from E3. Every configuration is evaluated on **both** Clotho (caption metrics) and the speech-in-scene benchmark (attribute metrics).

**Phase 1 Baselines**

| ID  | Captioner        | Context    | Sound tagger | Fusion | Gating |
| --- | ---------------- | ---------- | ------------ | ------ | ------ |
| B1  | CLAPCap          | audio only | -            | none   | -      |
| B2  | Qwen2-Audio      | audio only | -            | none   | -      |
| B3  | Audio Flamingo 3 | audio only | -            | none   | -      |

**Phase 2 Single add-on**

| ID  | Captioner   | Context | Sound tagger         | Fusion           | Gating |
| --- | ----------- | ------- | -------------------- | ---------------- | ------ |
| S1  | Qwen2-Audio | +T      | -                    | prompt injection | VAD    |
| S2  | Qwen2-Audio | +S      | PANNs-FT             | prompt injection | VAD    |
| S3  | Qwen2-Audio | +S      | YAMNet-FT            | prompt injection | VAD    |
| S4  | Qwen2-Audio | +S      | PANNs-FT + YAMNet-FT | prompt injection | VAD    |
| S5  | Qwen2-Audio | +A      | -                    | prompt injection | VAD    |
| S6  | Qwen2-Audio | +E      | -                    | prompt injection | VAD    |

**Phase 3 Combinations**

| ID  | Captioner   | Context       | Sound tagger | Fusion           | Gating |
| --- | ----------- | ------------- | ------------ | ---------------- | ------ |
| M1  | Qwen2-Audio | +T +S\*       | S\*          | prompt injection | VAD    |
| M2  | Qwen2-Audio | +T +A +E      | -            | prompt injection | VAD    |
| M3  | Qwen2-Audio | +A +E         | -            | prompt injection | VAD    |
| M4  | Qwen2-Audio | +T +S\* +A +E | S\*          | prompt injection | VAD    |

**Phase 4 Leave-one-out**

| ID  | Captioner   | Context    | Sound tagger | Fusion           | Gating |
| --- | ----------- | ---------- | ------------ | ---------------- | ------ |
| L1  | Qwen2-Audio | +S\* +A +E | S\*          | prompt injection | VAD    |
| L2  | Qwen2-Audio | +T +S\* +E | S\*          | prompt injection | VAD    |
| L3  | Qwen2-Audio | +T +S\* +A | S\*          | prompt injection | VAD    |

**Phase 5 Fusion and gating**

| ID  | Captioner   | Context | Sound tagger | Fusion                      | Gating                            |
| --- | ----------- | ------- | ------------ | --------------------------- | --------------------------------- |
| F1  | Qwen2-Audio | full    | S\*          | template (no LLM)           | VAD + confidence                  |
| F2  | Qwen2-Audio | full    | S\*          | LLM rewrite of base caption | VAD + confidence                  |
| G1  | Qwen2-Audio | full    | S\*          | prompt injection            | none                              |
| G2  | Qwen2-Audio | full    | S\*          | prompt injection            | VAD only                          |
| G3  | Qwen2-Audio | full    | S\*          | prompt injection            | VAD + confidence                  |
| G4  | Qwen2-Audio | full    | S\*          | prompt injection            | VAD + confidence + min speech 1 s |

**Phase 6 Captioner transfer**

| ID  | Captioner        | Context | Sound tagger | Fusion                      | Gating        |
| --- | ---------------- | ------- | ------------ | --------------------------- | ------------- |
| X1  | CLAPCap          | full    | S\*          | LLM rewrite of base caption | best of G1-G4 |
| X2  | Audio Flamingo 3 | full    | S\*          | prompt injection            | best of G1-G4 |
| X3  | Qwen2-Audio      | full    | S\*          | prompt injection            | best of G1-G4 |

### 9.3 What each phase answers

| Phase                | Question                                          | How to read it                                                                                               |
| -------------------- | ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| 1 Baselines          | How good are the captioners alone?                | Lower bound, and choice of reference captioner                                                               |
| 2 Single add-on      | Which module helps by itself?                     | Gain of S1 to S6 over B2                                                                                     |
| 3 Combinations       | Do modules add up?                                | M4 against the best single add-on                                                                            |
| 4 Leave-one-out      | Is every module needed?                           | Drop of L1 to L3 (and M2, which is "full minus sound tags") against M4. A module with no drop can be removed |
| 5 Fusion and gating  | How should the evidence be injected and filtered? | F1 against F2 against M4. G1 to G4 show what VAD and confidence gating bring                                 |
| 6 Captioner transfer | Does the result hold on other captioners?         | X1 to X3 against B1 to B3                                                                                    |

### 9.4 Protocol

- Same test audio, same decoding settings (temperature, beams, maximum length) for every configuration. Fixed prompt template, with the prompt text stored with the results.
- Select thresholds and hyperparameters on the validation data only. Run the test data once per final configuration.
- Report mean and standard deviation over at least 3 seeds for the trained modules, and bootstrap confidence intervals for caption metrics.
- Log for each run: configuration ID, module versions, checkpoint hashes, prompt, and the evidence JSON for every clip, so that any caption can be traced to its inputs.
- A configuration is an improvement only if it raises the attribute hit-rate without lowering FENSE or raising the hallucination rate beyond the confidence interval.

## 10. References

- [Silero VAD](https://github.com/snakers4/silero-vad)
- [OpenAI Whisper](https://github.com/openai/whisper)
- [HuBERT](https://huggingface.co/facebook/hubert-base-ls960)
- [WavLM](https://huggingface.co/microsoft/wavlm-base-plus)
- [Wav2Vec2](https://huggingface.co/facebook/wav2vec2-base)
- [emotion2vec](https://github.com/ddlBoJack/emotion2vec)
- [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn)
- [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet)
- [Microsoft CLAP](https://github.com/microsoft/CLAP)
- [Qwen2-Audio](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct)
- [Audio Flamingo 3](https://huggingface.co/nvidia/audio-flamingo-3-hf)
- [Common Voice](https://www.kaggle.com/datasets/mozillaorg/common-voice)
- [CREMA-D](https://www.kaggle.com/datasets/ejlok1/cremad)
- [FSD50K Dataset](https://zenodo.org/records/4060432)
- [Clotho Dataset](https://zenodo.org/records/4783391)

---

**Audio Captioning AI — Generative AI Academic Project**
