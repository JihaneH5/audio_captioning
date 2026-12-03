"""Amplitude-preserving transforms ported from the supplied baseline."""
import math
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
SR = 16000

def read_audio(path, max_duration=120, resampler="polyphase"):
    try:
        info = sf.info(path)
        if info.channels < 1 or info.channels > 8 or info.samplerate > 192000 or info.frames * info.channels * 4 > 128 * 1024**2:
            raise ValueError('Decoded audio exceeds supported memory limits')
        if info.frames <= 0 or info.samplerate <= 0 or info.duration > max_duration:
            raise ValueError('Audio is empty or exceeds maximum duration')
        wave, rate = sf.read(path, dtype='float32', always_2d=True)
    except (RuntimeError, OSError) as exc:
        raise ValueError('Unreadable WAV/FLAC audio') from exc
    if not wave.size or not np.isfinite(wave).all(): raise ValueError('Invalid audio samples')
    wave = wave.mean(axis=1)
    if rate != SR:
        if resampler == "soxr":
            import soxr
            wave = soxr.resample(wave,rate,SR)
        else:
            g = math.gcd(rate, SR)
            wave = resample_poly(wave, SR // g, rate // g)
    return np.asarray(np.clip(wave, -1, 1), dtype=np.float32)

def complement(intervals, n):
    result, cursor = [], 0
    for start, end in sorted(intervals):
        start, end = max(0, int(start)), min(n, int(end))
        if end <= start: continue
        if start > cursor: result.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < n: result.append((cursor, n))
    return result

def split_intervals(intervals, size):
    return [(a, min(a + size, end)) for start, end in intervals for a in range(start, end, size)]

def beats_windows(clip, n=SR*10):
    if not len(clip): raise ValueError('Empty BEATs input')
    out = []
    for s in range(0, len(clip), n):
        if s > 0 and len(clip)-s < SR: break
        piece = clip[s:s+n]
        if len(piece) < n: piece = np.tile(piece, math.ceil(n/len(piece)))
        out.append(piece[:n].astype(np.float32))
    return np.stack(out)

def batches(items, size):
    for start in range(0, len(items), size): yield items[start:start+size]
