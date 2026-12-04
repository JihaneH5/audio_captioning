"""Worker warm-up uses only software fixtures; no models are inferred."""
from queue import Queue
from types import SimpleNamespace
from src.engine import worker

def test_low_memory_warmup_unloads_between_models(monkeypatch):
    calls=[]
    class Registry:
        def get(self,name):calls.append(('load',name))
        def unload(self,name):calls.append(('unload',name))
        def status(self):return {}
    pipeline=SimpleNamespace(registry=Registry(),llama=SimpleNamespace(health_check=lambda:{}))
    monkeypatch.setattr('src.engine.Pipeline',lambda config:pipeline)
    incoming,outgoing=Queue(),Queue();incoming.put(None)
    worker({'warmup':['beats','wavlm'],'low_memory':True},incoming,outgoing)
    assert calls==[('load','beats'),('unload','beats'),('load','wavlm'),('unload','wavlm')]
