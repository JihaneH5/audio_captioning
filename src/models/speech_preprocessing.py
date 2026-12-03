"""Exact deterministic transforms shared with the preserved baseline."""
import numpy as np
import soundfile as sf
SR = 16000

def age_input(wave):
    """Same trim, peak, center/repeat, PCM16 quantization, normalization as teammate notebook."""
    import librosa
    y, _ = librosa.effects.trim(wave, top_db=30)
    if len(y) < SR or np.max(np.abs(y)) < 1e-4:
        return None
    y = y / np.max(np.abs(y)) * 0.95
    n = SR*5
    if len(y) >= n:
        start = (len(y)-n)//2
        y = y[start:start+n]
    else:
        y = np.tile(y, int(np.ceil(n/len(y))))[:n]
    # Training preprocessing wrote PCM_16 before normalization; reproduce that roundtrip.
    import io
    buffer = io.BytesIO()
    sf.write(buffer, y, SR, format="WAV", subtype="PCM_16")
    buffer.seek(0)
    y, _ = sf.read(buffer, dtype="float32")
    return ((y-y.mean())/(y.std()+1e-7)).astype(np.float32)

def emotion_input(wave):
    """Exact deterministic validation transform from CREMA-D notebook: crop, norm, zero-pad."""
    n = SR*3
    if len(wave) > n:
        start = (len(wave)-n)//2
        wave = wave[start:start+n]
    wave = (wave-wave.mean()) / np.sqrt(wave.var()+1e-7)
    return np.pad(wave, (0, max(0,n-len(wave)))).astype(np.float32)
