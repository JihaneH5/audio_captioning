# Phase 1 audit — 2026-12-03

- Local workspace was empty; cloned `https://github.com/JihaneH5/audio_captioning` preserving Git history.
- Base: `1f983ed` (main); only remote main existed. Initial working tree clean. Dedicated branch `feature/webapp-restructure`.
- Existing Python model, app, pipeline and test files were zero-byte scaffolds. requirements.txt was empty. No model weights/training notebooks were available. Existing figures, directories and historical documentation preserved.
- Original README described a previous HuBERT/PANNs/YAMNet/general-captioner plan. Archived unchanged as `docs/architecture/previous_README.md`; current README reflects user-requested BEATs/WavLM architecture.
- Supplied baseline: Desktop `audio_captioning_final.py` (not a repository-tracked `audio_captioning_final(2).py`). SHA-256 `5d45073dcb6ea767591de205bb6d8b8ad46ea6ed8361c6269e82d9f190b1622f`. Copied unchanged to ignored local `legacy/audio_captioning_final.py` to avoid publishing individual model architectures.
- Audited amplitude-preserving read/resample, VAD, 10 s tiled BEATs framing/FP32, per-class thresholds, 5 s WavLM and 3 s emotion transforms, Whisper segments, subprocess sound inference, disk intermediates, model reload/unload and Qwen/factual fallback.
- Baseline weaknesses targeted: repeated model initialization, per-segment inference, multiple temporary arrays, subprocess startup, global GC/cache clearing, checkpoint availability tightly coupled to all stages.
- Scientific parity cannot be asserted without original checkpoints and team source. Software preprocessing parity can be tested independently.
