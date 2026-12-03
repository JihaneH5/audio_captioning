"""Software checks only; synthetic tensors are never production predictions."""
import json
from pathlib import Path
import numpy as np
import pytest
from src.models.speech_preprocessing import emotion_input
from src.fusion.evidence import filter_evidence
from src.fusion.validation import validate_rows
from src.models.beats import Adapter as BEATs
from src.models.wavlm import Adapter as WavLM
from src.models.wav2vec2 import Adapter as Emotion
from src.models.base import ModelNotAvailable

@pytest.mark.parametrize('adapter',[BEATs,WavLM,Emotion])
def test_trained_checkpoint_missing(adapter,tmp_path):
    obj=adapter({'checkpoint':str(tmp_path/'absent.pt'),'device':'cpu'})
    with pytest.raises(ModelNotAvailable): obj.checkpoint()

def test_emotion_reference_transform():
    wave=np.linspace(-.4,.6,60000,dtype=np.float32)
    crop=wave[6000:54000]
    expected=(crop-crop.mean())/np.sqrt(crop.var()+1e-7)
    np.testing.assert_array_equal(emotion_input(wave),expected)
    short=emotion_input(wave[:10000])
    assert short.shape==(48000,)
    assert np.all(short[10000:]==0)

def test_skipped_evidence_is_explicit(cfg):
    row={'start':0.,'end':.1,'status':'skipped','reason':'too_short'}
    result=filter_evidence({'wavlm':[row]},cfg['models'])
    assert result['wavlm'][0]['status']=='skipped'
    assert 'age' not in result['wavlm'][0]

def test_published_notebook_provenance():
    import hashlib
    root=Path(__file__).resolve().parents[1]
    manifest=json.loads((root/'docs/notebook_provenance.json').read_text())
    for item in manifest:
        path=root/'notebooks/training'/item['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['published_sha256']
        notebook=json.loads(path.read_text(encoding='utf-8'))
        assert notebook['nbformat']==4
        for cell in notebook['cells']:
            for output in cell.get('outputs',[]):
                assert 'data:audio' not in json.dumps(output).lower()

def test_revision_lock():
    lock=json.loads((Path(__file__).resolve().parents[1]/'configs/models.lock.json').read_text())
    assert all(len(v['revision'])==40 for v in lock.values())
    assert lock['beats']['filename']=='best.pt'
