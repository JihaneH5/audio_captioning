# Verification record

- Supplied desktop integration script and vendor copy: identical SHA-256 `5d45073dcb6ea767591de205bb6d8b8ad46ea6ed8361c6269e82d9f190b1622f`.
- Study unit/integrity tests: 8 passed. Tests use explicitly labeled synthetic fixtures only for software validation; no fixture is an experimental observation.
- Application plus study regression tests: **61 passed**, 14 dependency deprecation warnings, in 33.56 seconds. The initial sandboxed run could not create Windows multiprocessing pipes; rerunning with that OS permission passed. No application source was changed.
- Real three-recording pilot: 30/30 outputs stored; 26 accepted LLM generations, 3 deterministic templates, 1 LLM/schema failure with factual fallback. See pilot_validation.json and results/pilot. This is not a human quality evaluation.
- Dataset integrity: 35 distinct audio hashes, no selected speaker/source reuse, correct category counts, mono 16 kHz and 5–20 second bounds. Source-ID exclusion covers FSD50K dev train/validation IDs; unknown foundation pretraining overlap remains.
- Workbook prototype: actual pilot data exported with typed numeric cells; all three sheets rendered and inspected, no formula-error matches. Final test exports must be regenerated after test execution.

Reproduce tests from the repository root:

```powershell
$env:PYTHONPATH='.test-deps'
.\.venv\Scripts\python.exe -m pytest -q tests ablation_study/tests --disable-warnings
.\.venv\Scripts\python.exe ablation_study/scripts/validate_pilot.py
```
