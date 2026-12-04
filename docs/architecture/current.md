# Application architecture

```mermaid
flowchart TD
 A[WAV / FLAC upload] --> B[Flask validation]
 B --> C[Bounded queue / single dedicated process]
 C --> D[Mono 16 kHz, preserved amplitude]
 D --> V[Silero VAD]
 D --> E[BEATs FP32 / 10 s windows]
 V --> W[WavLM / 5 s speech chunks]
 V --> X[Wav2Vec2 / 3 s speech chunks]
 V --> T[Whisper / 28 s speech chunks]
 E --> F[Validated confidence-filtered evidence]
 W --> F
 X --> F
 T --> F
 V --> F
 F --> K[Private expiring evidence cache]
 K --> Q[Llama 3.1 8B context, tone and caption]
 Q --> R[JSON validation / factual fallback]
 R --> U[Caption, evidence and measured timings]
```

One inference process handles one audio job at a time. Silero VAD completes first. On CPU, a configurable bounded thread pool can overlap BEATs, WavLM, Wav2Vec2 and Whisper; Llama starts only after these branches finish. CUDA placement and low-memory mode retain serial acoustic execution. Stage status is emitted by actual execution. Partial failure retains valid independent evidence. Model rows keep timestamps; non-speech-only BEATs requires VAD. No diarization, source separation or verified speaker identity is claimed. `docs/architecture.md` and `enriched-audio-captioning.png` describe previous research and remain unchanged for provenance; this file is the current architecture.

The supplied current diagram is [Llama architecture](llama-audio-captioning.png). Qwen is restricted to offline experimental comparisons.
