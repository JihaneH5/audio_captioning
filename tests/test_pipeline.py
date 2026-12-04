"""Software-only adapters below are test fixtures, never production predictions."""
import numpy as np
import soundfile as sf
from src.pipeline import Pipeline
from src.models.base import ModelAdapter

class TestVAD(ModelAdapter):
    __test__=False
    def load(self):self.loaded=True
    def predict(self,segments,language):return []

def test_missing_models(cfg,tmp_path):
    path=tmp_path/'audio.wav';sf.write(path,np.zeros(16000),16000)
    pipeline=Pipeline(cfg);events=[]
    result=pipeline.run(path,'fr','en',lambda *x:events.append(x),'hash')
    assert result['stages']['silero_vad']=='unavailable'
    assert result['stages']['whisper']=='skipped'
    assert result['evidence']['non_speech_intervals'] is None
    assert result['generation']=='factual_fallback'
    assert result['evidence']['warnings'];assert not pipeline.cache

def test_speech_free(cfg,tmp_path):
    path=tmp_path/'audio.wav';sf.write(path,np.zeros(16000),16000)
    pipeline=Pipeline(cfg);pipeline.registry.instances['silero_vad']=TestVAD({'device':'cpu'})
    result=pipeline.run(path,'en','fr',lambda *x:None,'hash')
    assert result['evidence']['silero_vad']==[]
    assert result['stages']['wavlm']=='skipped'
    assert result['evidence']['non_speech_intervals']==[{'start':0.0,'end':1.0}]

def test_cache_key_and_expiry(cfg):
    p=Pipeline(cfg);key=p.key('audio','en')
    assert key!=p.key('audio','fr')
    cfg['models']['beats']['version']='new';assert key!=p.key('audio','en')
    p.cache['expired']={'expires':0,'audio_hash':'a'};p.purge();assert not p.cache

class FixtureSound(ModelAdapter):
    def load(self):self.loaded=True
    def predict(self,segments,language):
        return [{'start':s['start'],'end':s['end'],'scores':{str(i):0.0 for i in range(200)}} for s in segments]

class FixtureLlama:
    config={'retries':0}
    def predict(self,messages):raise RuntimeError('LLM disabled in software test')

def test_evidence_cache_skips_acoustic_models(cfg,tmp_path):
    cfg['low_memory']=False
    path=tmp_path/'audio.wav';sf.write(path,np.zeros(16000),16000)
    p=Pipeline(cfg);p.llama=FixtureLlama()
    p.registry.instances={'silero_vad':TestVAD({'device':'cpu'}),'beats':FixtureSound({'device':'cpu'})}
    first=p.run(path,'en','en',lambda *x:None,'same-audio')
    assert first['performance']['cache_hit'] is False
    second=p.run(path,'en','fr',lambda *x:None,'same-audio')
    assert second['performance']['cache_hit'] is True
    assert second['output_language']=='fr'
    assert second['stages']['beats']=='skipped'
    p.purge('same-audio');assert not p.cache


def test_pipeline_beats_discards_subsecond_tail(cfg,tmp_path):
    class RecordingSound(FixtureSound):
        received=[]
        def predict(self,segments,language):
            self.received.extend(segments)
            return super().predict(segments,language)
    cfg['low_memory']=False
    path=tmp_path/'tail.wav';sf.write(path,np.zeros(170000),16000)
    p=Pipeline(cfg);p.llama=FixtureLlama()
    sound=RecordingSound({'device':'cpu'})
    p.registry.instances={'silero_vad':TestVAD({'device':'cpu'}),'beats':sound}
    result=p.run(path,'en','en',lambda *x:None,'tail-audio')
    assert len(sound.received)==1
    assert sound.received[0]['end']==10.0
    assert result['stages']['beats']=='completed'
