# English audio-captioning ablation study

This directory is independent of the Flask application. It contains a reproducible, small exploratory study, not a benchmark claiming state-of-the-art caption quality. Actual completion counts and measured values are in `results/analysis/status.json` and the generated report. Missing experiments are never filled with simulated predictions.

## Corpus and annotation status

There are 30 test recordings (8 speech, 6 environmental, 10 controlled speech/sound mixtures, 6 difficult mixtures) and five separate tuning recordings. Audio is mono, 16 kHz PCM16, 5–12 seconds. Sources are LibriSpeech **test-clean** and the permissively licensed ESC-10 subset. The selected LibriSpeech speakers and Freesound source recordings are unique across the entire collection. ESC tuning/test components use folds 4/5 respectively. All 40,966 FSD50K development source IDs (train and validation) are excluded. Unknown foundation-model pretraining overlap and any undocumented team training remain limitations.

`manifest.json` records original IDs, URLs, hashes, licenses, attribution, mixture SNR and gain. `annotations.csv` contains human dataset transcriptions/class annotations. Captions assembled from those annotations are **constructed references awaiting human verification**. They are not human-written audio captions. Age, voice label, vocal expression, semantic topic and textual tone remain unknown. Mixture component labels establish source presence, not verified perceptual audibility. Dataset labels do not exhaustively annotate every background event.

Full-clip RMS mixtures use +10 dB SNR for ordinary mixtures and -5/0 dB for difficult cases. Two individually RMS-normalized environmental components are averaged in difficult cases. Environmental audio is tiled/truncated to the full speech duration; a common gain prevents clipping. This is not active-speech SNR. Public licensed audio is included; original source archives and model weights are excluded.

## Scientific configuration and variants

The unmodified supplied integration script is preserved in `vendor/audio_captioning_final.py`. Its original prompt, few-shot examples, JSON parser, caption post-processing, audio transforms and aggregation are reused. Persistent existing application adapters load the same trained checkpoints; only the study scripts are added to the repository. No model is retrained.

English input/output; full-audio BEATs FP32 on CPU; global BEATs threshold 0.3; Whisper-small; Ollama Llama 3.1 8B; temperature 0; context 4096; JSON mode; no streaming; 900-second request timeout. The original source does not set a generation-token bound, and the study preserves this behavior. Acoustic models run on CPU with batch size one and four PyTorch threads after Silero initialization. Raw predictions are reused across ablations. Speech branches rerun without VAD for A5 and the standalone transcript baseline.

| Variant | Controlled change |
|---|---|
| A0 | Complete proposed system |
| A1 | Remove BEATs evidence before prompt, style and fallback |
| A2 | Remove WavLM evidence |
| A3 | Remove Wav2Vec2 evidence |
| A4 | Remove Whisper transcript |
| A5 | Remove Silero VAD; rerun speech branches over full recording |
| A6 | Remove BEATs score threshold and confidence-margin rejection from raw predictions; retain original top-five rank limit and label cleaning |
| A8 | Qwen2.5 3B with exactly A0 evidence and messages |
| A10 | Original deterministic factual evidence template |
| B1 | Full-recording Whisper + Qwen2.5, transcript-only prompt with no multimodal examples |

A6 removes filtering of evidence, not uncertainty wording in the original caption style. B1 deliberately uses a transcript-only prompt: comparing B1 with A0 changes both evidence and LLM, while A8 isolates the LLM replacement. A0/A4 retain original VAD-dependent acoustic processing. The original prompt/style can themselves introduce awkward phrasing; these are retained to preserve the requested baseline.

## Execute in PowerShell

From the repository root, using the existing inference environment and installed checkpoints:

```powershell
.\.venv\Scripts\python.exe ablation_study/scripts/collect_dataset.py
.\.venv\Scripts\python.exe -m pip install --target ablation_study/cache/analysis_deps -r ablation_study/requirements-analysis.txt
.\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'ablation_study/cache/analysis_deps'); import nltk; nltk.download('wordnet',download_dir='ablation_study/cache/nltk_data')"
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" list
# Install only if not already available:
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull llama3.1:8b
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" pull qwen2.5:3b
.\.venv\Scripts\python.exe -u ablation_study/scripts/run_study.py --pilot
# Inspect pilot output and run software checks before freezing:
$env:PYTHONPATH='.test-deps'
.\.venv\Scripts\python.exe -m pytest -q ablation_study/tests
.\.venv\Scripts\python.exe ablation_study/scripts/validate_pilot.py
.\.venv\Scripts\python.exe -u ablation_study/scripts/run_study.py --split tuning --freeze
.\.venv\Scripts\python.exe -u ablation_study/scripts/run_study.py --split test
.\.venv\Scripts\python.exe ablation_study/scripts/analyze.py
.\.venv\Scripts\python.exe ablation_study/scripts/report.py
```

If `.test-deps` is not present, install `requirements-dev.txt` in your test environment. Ollama must be running locally on port 11434. Existing checkpoint placement is documented in the parent project. Frozen checkpoints are verified by hashes, not bundled. The configuration is frozen only after all 50 tuning outputs exist and the 30-output pilot has passed its implementation audit. Model generation failures remain recorded as failures rather than being discarded. Test inference refuses to start without the freeze file. Do not edit source, checkpoints, or dataset after freezing.

Rerun the same command after interruption. Completed records and exact repeated requests are reused. A partial write is atomic and is never treated as a completed result. Do not run two study workers simultaneously. A failed generation is explicitly saved with its factual fallback; it is not silently retried on resume. Investigate failures before intentionally archiving affected records and rerunning. Cached generation latency belongs to the original request and is excluded from uncached latency summaries.

## Outputs and interpretation

`results/{pilot,tuning,test}/VARIANT/ID.json` stores each actual report, final/raw caption, exact prompt, raw LLM responses, errors, generation status, timings and cache flags. Raw acoustic scores are exported separately for reproducibility. Config, dataset and source hashes link the observations to the protocol.

`results/analysis/` contains per-recording CSV, category and overall summaries, paired differences, 10,000-resample percentile bootstrap intervals (seed 42), LaTeX tables, 300-DPI PNG and vector PDF plots, and blinded human-rating forms. The workbook is an export of the same calculated observations; refresh by rerunning its builder after analysis. The notebook invokes the same analysis, avoiding a second statistical implementation.

Read `METRICS.md` before interpreting any score. BLEU/METEOR/ROUGE-L use constructed references and are automatic proxies. CIDEr, verified emotion/age/voice accuracy, and human ratings are unavailable for this corpus. Small category groups and multiple comparisons limit statistical conclusions. Uncached LLM latency includes retries and can include model loading; it is not full independent end-to-end architecture latency.

Human raters receive only `human_evaluation_blind.csv` and the corresponding audio. Withhold the key and model reports. Rate coverage, faithfulness and fluency independently on a predefined 1–5 scale; leave uncertain items blank and record notes. Do not fill rating fields with model outputs. A designated coordinator retains the key. No human ratings are supplied by this study.

Authors: Hajar LAZIZ and Jihane HAMOUCHI. Supervisor: Prof. Mohamed Amine CHADI. Master in Artificial Intelligence, Faculty of Sciences Semlalia, Cadi Ayyad University.

## Notebook and workbook export

Optional notebook execution dependencies remain separate from application dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install --target ablation_study/cache/analysis_deps -r ablation_study/requirements-notebook.txt
.\.venv\Scripts\python.exe ablation_study/scripts/execute_notebook.py
```

The Excel builder uses the Codex bundled Artifact Tool. On this Windows environment, reproduce its export with:

```powershell
New-Item -ItemType Directory -Force ablation_study/cache/artifact | Out-Null
if (-not (Test-Path ablation_study/cache/artifact/node_modules)) {
  New-Item -ItemType Junction -Path ablation_study/cache/artifact/node_modules -Target "$env:USERPROFILE/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules" | Out-Null
}
Copy-Item ablation_study/scripts/export_workbook.mjs ablation_study/cache/artifact/export_workbook.mjs
& "$env:USERPROFILE/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe" ablation_study/cache/artifact/export_workbook.mjs ablation_study/results/analysis
```

Outside Codex, CSV, LaTeX, figures and the notebook remain reproducible without Artifact Tool; open the included XLSX or import the CSV tables into Excel. Do not interpret the workbook as a live model: it is a typed snapshot of the externally calculated statistical results. Regenerate it after changing observations.

After installing the documented dependencies and collecting the corpus, the full resumable sequence can also be run with one command:

```powershell
powershell -ExecutionPolicy Bypass -File ablation_study/scripts/run_all.ps1
```

This process executes local models and may take hours on CPU. Keep the computer awake. It stops on implementation/runtime errors, preserves recorded model-generation failures, and does not publish or merge automatically. Run only one inference sequence at a time. The script resumes an existing frozen study without re-tuning it.

The saved `messages` field retains the prepared retry history; after a terminal schema failure it can include an unsent final repair instruction. `raw_responses` contains only responses actually received. At most two requests are attempted. Zero acoustic timings denote skipped branches with no detected speech.
