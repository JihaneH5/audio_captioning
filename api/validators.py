from pathlib import Path
import soundfile as sf
from src.preprocessing import read_audio

class APIError(Exception):
    def __init__(self, message, status=400): self.message, self.status = message, status

def language(value, allow_auto=False):
    if allow_auto and value == 'auto': return value
    if value not in ('en','fr'): raise APIError('Language must be en or fr')
    return value

def validate_audio(path, filename, max_duration):
    extension = Path(filename).suffix.lower()
    if extension not in ('.wav','.flac'): raise APIError('Only WAV and FLAC are enabled; MP3 decoder is not configured',415)
    try:
        info = sf.info(path)
        if info.format not in ('WAV','WAVEX','FLAC'): raise ValueError('Container mismatch')
        if (extension=='.flac') != (info.format=='FLAC'): raise ValueError('Extension mismatch')
        wave = read_audio(path,max_duration)
        return len(wave)/16000
    except (ValueError,RuntimeError,OSError) as exc: raise APIError('Invalid, empty or over-duration audio',400) from exc
