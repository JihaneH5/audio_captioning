# Audio Captioning AI

### Intelligent Audio Understanding and Caption Generation Using Generative AI

**Academic Project — Generative Artificial Intelligence**

## 1. Project Overview

Audio Captioning AI is a multimodal artificial intelligence project designed to analyze audio recordings and automatically generate meaningful natural-language descriptions.

The system aims to combine speech recognition, emotion analysis, voice characteristics, environmental sound detection, and generative AI to produce detailed, context-aware audio captions.

Unlike traditional audio captioning systems that generate a single general description, this project explores how specialized pretrained models can enrich audio descriptions with additional acoustic and contextual information.

## 2. Project Objectives

The main objectives are:

- Detect speech and non-speech segments in audio recordings.
- Transcribe spoken content into text.
- Recognize emotions expressed through speech.
- Estimate speaker age and voice-based gender characteristics.
- Identify environmental and background sounds.
- Generate automatic audio captions using pretrained generative models.
- Combine information from specialized models into enriched audio descriptions.
- Evaluate and improve model performance through fine-tuning and experimentation.

## 3. System Architecture

The proposed system follows a modular architecture:

```text
                     INPUT AUDIO
                          |
                    Audio Processing
                          |
                      Silero VAD
                          |
             +------------+------------+
             |                         |
       SPEECH ANALYSIS          SOUND ANALYSIS
             |                         |
         Whisper                  PANNs / YAMNet
       Transcription              Sound Detection
             |
         emotion2vec
      Emotion Recognition
             |
          Wav2Vec2
     Age / Gender Estimation
             |                         |
             +------------+------------+
                          |
                   Feature Fusion
                          |
                  Audio Captioning
            CLAPCap / Qwen2-Audio /
                 Audio Flamingo 3
                          |
                  ENRICHED CAPTION
                          |
                   Gradio Interface
```

The captioning model processes the original audio, while the specialized models provide additional information for the final description.

## 4. Models and Technologies

| Model | Task | Framework |
|---|---|---|
| Silero VAD | Voice Activity Detection | PyTorch |
| Whisper | Automatic Speech Recognition | PyTorch |
| emotion2vec | Speech Emotion Recognition | PyTorch / FunASR |
| Wav2Vec2 | Voice-based age and gender estimation | PyTorch / Transformers |
| PANNs CNN14 | Environmental Sound Classification | PyTorch |
| YAMNet | Environmental Sound Classification | TensorFlow |
| CLAPCap | Automatic Audio Captioning | PyTorch |
| Qwen2-Audio | Audio understanding and text generation | Transformers |
| Audio Flamingo 3 | Advanced audio-language understanding | PyTorch |

The final captioning model will be selected based on experimental results and available computational resources.

Age and gender predictions are estimates inferred from voice characteristics and should not be interpreted as verified personal attributes.

## 5. Datasets

The project uses different datasets depending on the audio analysis task.

| Dataset | Associated Model | Purpose |
|---|---|---|
| AVA-Speech | Silero VAD | Speech activity detection |
| Common Voice / FLEURS | Whisper | Speech transcription |
| RAVDESS / CREMA-D | emotion2vec | Speech emotion recognition |
| Age/gender-labeled speech dataset (to be selected) | Wav2Vec2 | Voice attribute estimation |
| FSD50K | PANNs / YAMNet | Environmental sound classification |
| Clotho v2.1 | Audio Captioning | Caption generation and evaluation |

Datasets are stored externally and are not uploaded directly to this repository.

## 6. Model Training and Evaluation

The project follows a common experimental methodology:

1. Dataset exploration and audio preprocessing.
2. Pretrained model loading and baseline evaluation.
3. Transfer learning and fine-tuning where technically supported.
4. Validation and hyperparameter optimization.
5. Final evaluation on an independent test set.
6. Model checkpoint saving.
7. Integration into the audio captioning pipeline.

### Evaluation Metrics

| Task | Metrics |
|---|---|
| Voice Activity Detection | Precision, Recall, F1-score |
| Speech Recognition | WER, CER |
| Emotion Recognition | Accuracy, Macro-F1 |
| Age Estimation | MAE |
| Voice-based Gender Classification | Accuracy, Macro-F1 |
| Sound Classification | mAP, Precision, Recall, F1 |
| Audio Captioning | BLEU, METEOR, SPIDEr, FENSE |

## 7. References

- [Silero VAD](https://github.com/snakers4/silero-vad)
- [OpenAI Whisper](https://github.com/openai/whisper)
- [emotion2vec](https://github.com/ddlBoJack/emotion2vec)
- [Wav2Vec2](https://huggingface.co/docs/transformers/model_doc/wav2vec2)
- [PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn)
- [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet)
- [Microsoft CLAP](https://github.com/microsoft/CLAP)
- [Qwen2-Audio](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct)
- [Audio Flamingo 3](https://huggingface.co/nvidia/audio-flamingo-3-hf)
- [FSD50K Dataset](https://zenodo.org/records/4060432)
- [Clotho Dataset](https://zenodo.org/records/4783391)

---

**Audio Captioning AI — Generative AI Academic Project**

*Developed collaboratively for educational and research purposes.*