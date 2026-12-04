"""Software-only concurrency fixtures, never production predictions."""
import threading
import numpy as np
import soundfile as sf
from src.pipeline import Pipeline
from src.models.base import ModelAdapter

def test_parallel_overlap_and_llm_dependency(cfg,tmp_path):
    cfg.update(low_memory=False,execution={'audio_workers':2,'torch_threads':1})
    for model in cfg['models'].values():model['device']='cpu'
    path=tmp_path/'test.wav';sf.write(path,np.zeros(16000),16000)
    barrier=threading.Barrier(2,timeout=10);seen=[];lock=threading.Lock()
    class Fixture(ModelAdapter):
        def __init__(self,name):super().__init__({'device':'cpu'});self.name=name
        def load(self):pass
        def predict(self,segments,language):
            if self.name=='silero_vad':return [{'start':0.,'end':1.}]
            if self.name in ('whisper','beats'):barrier.wait()
            with lock:seen.append(self.name)
            rows=[]
            for s in segments:
                r={'start':s['start'],'end':s['end']}
                if self.name=='whisper':r['text']='Software test'
                elif self.name=='beats':r['scores']={str(i):0. for i in range(200)}
                elif self.name=='wavlm':r.update(age={'adult':.9},gender={'voice':.9})
                else:r['scores']={'neutral':.9}
                rows.append(r)
            return rows
    class TestLLM:
        config={'retries':0}
        def predict(self,messages):
            assert set(seen)=={'beats','whisper','wavlm','wav2vec2'}
            return {'caption':'Software test','text_context':'','textual_tone':''}
    p=Pipeline(cfg);p.registry.instances={n:Fixture(n) for n in cfg['models']};p.llama=TestLLM()
    events=[];r=p.run(path,'en','en',lambda n,s,*_:events.append((n,s)),'test')
    assert all(s=='completed' for s in r['stages'].values())
    assert r['performance']['audio_workers']==2
    assert events.index(('silero_vad','completed')) < events.index(('whisper','running'))
    assert list(r['evidence'])[:5]==['silero_vad','beats','wavlm','wav2vec2','whisper']

def test_low_memory_and_cuda_remain_serial(cfg):
    cfg['execution']={'audio_workers':4,'torch_threads':1};cfg['low_memory']=True
    assert Pipeline(cfg).execution_settings()[0]==1
    cfg['low_memory']=False;cfg['models']['whisper']['device']='cuda'
    assert Pipeline(cfg).execution_settings()[0]==1
