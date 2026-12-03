import numpy as np
import pytest
import soundfile as sf
from src.preprocessing import read_audio, beats_windows, complement

def test_resampling_and_amplitude(tmp_path):
    path=tmp_path/'stereo.wav';sf.write(path,np.full((8000,2),.2),8000,subtype='FLOAT')
    wave=read_audio(path);assert wave.shape==(16000,);assert abs(float(wave[100:-100].mean())-.2)<.001

def test_window_reference():
    clip=np.arange(170000,dtype=np.float32)
    windows=beats_windows(clip)
    assert windows.shape==(1,160000) # baseline drops a trailing sub-second remainder
    short=np.array([.1,.2],dtype=np.float32)
    assert np.array_equal(beats_windows(short)[0,:4],np.tile(short,2))

@pytest.mark.parametrize('samples',[np.array([],dtype=np.float32),np.array([float('nan')],dtype=np.float32)])
def test_invalid_samples(tmp_path,samples):
    path=tmp_path/'bad.wav';sf.write(path,samples,16000,subtype='FLOAT')
    with pytest.raises(ValueError):read_audio(path)

def test_corrupt_and_duration(tmp_path):
    path=tmp_path/'bad.wav';path.write_bytes(b'not audio')
    with pytest.raises(ValueError):read_audio(path)
    sf.write(path,np.zeros(32000),16000)
    with pytest.raises(ValueError):read_audio(path,max_duration=1)

def test_complement(): assert complement([(2,4),(3,6)],10)==[(0,2),(6,10)]


def test_beats_resampling_matches_notebook(tmp_path):
    import soxr
    samples=np.sin(np.arange(44100,dtype=np.float32)*.03)*.4
    path=tmp_path/'reference.wav';sf.write(path,samples,44100,subtype='FLOAT')
    expected=soxr.resample(samples,44100,16000)
    np.testing.assert_allclose(read_audio(path,resampler='soxr'),expected,atol=1e-7)
