# Test interface: launch and verification

The Flask dashboard adapts the user-supplied `Main.dc.html` design. Its mint/yellow palette, original SVG illustration and three-step introduction are retained. The unavailable `_runtime`/DCLogic framework is replaced by standard Jinja templates and JavaScript. Browser energy heuristics are not used as model predictions.

## Windows: first launch
Run PowerShell from the repository root (the folder containing `app.py`):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open **http://127.0.0.1:5000** and keep the terminal running. Stop it with Ctrl+C. Do not open the old HTML file directly: the interface needs the Flask API. No Node, React or frontend build is required. If the environment already exists, only the last command is needed. Do not run two copies of the server.

## Enable real AI analysis
Stop the application before installing dependencies or model assets:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-models.txt
.\.venv\Scripts\python.exe scripts/download_models.py --models beats wavlm wav2vec2 --beats-source
.\.venv\Scripts\python.exe scripts/download_models.py --models whisper
.\.venv\Scripts\python.exe scripts/verify_models.py
```

Install Ollama separately, then run `ollama pull qwen2.5:3b`. Keep the Ollama service running; use `ollama serve` only if it is not already running. Restart `.\.venv\Scripts\python.exe app.py` after installing the models.

Weights remain local and ignored by Git. Downloads require internet access and available disk space; they do not occur during an analysis request. `verify_models.py` checks strict loading, not scientific accuracy. Missing models are visibly marked unavailable, and the caption may be a factual fallback. See the README for remaining threshold/evaluation requirements. CPU inference can be slow; the configured worker timeout is 300 seconds and can be adjusted in a local configuration.

## Test a recording
1. Choose **Import audio** or drop a WAV/FLAC file. The default limits are 120 seconds and 30 MB. MP3/M4A/OGG uploads are not supported.
2. Alternatively, click **Record audio**, allow microphone access, and click **Stop recording**. Recording automatically stops at the configured duration limit. The browser converts it to mono PCM16 WAV; the server resamples to 16 kHz. Recording requires localhost or HTTPS and browser microphone permission.
3. Preview an English recording, then click **Analyze audio**. The test interface fixes both input and output language to English; there are no language selectors.
4. Inspect actual stage states, transcript, uncertain voice/emotion estimates, environmental sounds, caption, warnings and measured times.
5. Click **Regenerate caption** to generate another English caption using the extracted evidence.
6. Use **Copy caption** or **Download JSON**. **Delete session** deletes server audio/results/cache; **Clear audio** also clears the local preview.

The waveform/chart CDN and optional Google Fonts need network access. Native audio playback and text evidence remain usable if those assets cannot load. Do not interpret unavailable/skipped stages as valid negative predictions.

## Verification: 2026-12-04
- Python suite: **37 passed in 36.28 seconds**.
- JavaScript WAV encoder: **2 tests passed**, covering PCM headers, clipping, empty/invalid samples.
- All four JavaScript files passed Node syntax checks; Python compilation and Git whitespace checks passed.
- Desktop/mobile layouts and model availability were inspected in the browser.
- A one-second synthetic silent WAV (software fixture, not evaluation data) was uploaded through the actual file picker. The actual Flask worker completed and displayed unavailable acoustic models, skipped dependent stages and a labelled factual fallback.
- French output was regenerated in English with reused evidence. Downloaded JSON was inspected and confirmed the language and reuse flag. No browser console errors were observed during that flow.
- Real API cleanup is covered by the automated lifecycle tests. Microphone capture was not exercised against the user's physical microphone; its WAV encoding is tested separately.
- The exact `python app.py` launch command was checked with `/api/health`: `status=ok`, `worker_alive=true`. Temporary QA servers were stopped afterward.
- Real trained-model inference remains unverified here because checkpoints and Ollama are not installed. This UI verification does not establish model accuracy or full-system performance.

## Upload error troubleshooting
An earlier 64 KiB form-memory limit could falsely reject valid WAV data at multipart chunk boundaries with HTTP 413. The parser allowance is now 512 KiB while the overall request limit remains 30 MB by default. Restart Flask after updating the code. A genuine request over the configured size limit is still rejected with an explicit message. Model availability is independent of upload parsing: missing checkpoints are reported after a valid upload reaches the pipeline.

The interface is now English-only as requested. The API retains its existing bilingual contract for research scripts.

Upload/English-interface regression verification: **41 Python tests passed in 37.29 seconds**. The valid PCM chunk-boundary fixture reproduced HTTP 413 before the fix and returns HTTP 202 afterward; oversized requests/text fields remain rejected. JavaScript syntax checking passed.
