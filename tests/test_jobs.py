"""Queue timing tests use a non-predicting software worker fixture."""
import time
from queue import Queue
from api.jobs import JobManager

class TestProcess:
    def is_alive(self): return True

class TestEngine:
    __test__=False
    def __init__(self,config):
        self.incoming,self.outgoing,self.process=Queue(),Queue(),TestProcess()
        self.restarts=0
    def restart(self):self.restarts+=1;self.incoming=Queue();self.outgoing=Queue()
    def stop(self):pass

def wait_for(predicate):
    deadline=time.monotonic()+3
    while time.monotonic()<deadline:
        if predicate():return
        time.sleep(.05)
    assert predicate()

def test_timeout_and_cleanup(cfg,tmp_path):
    cfg['job_timeout']=.1;cfg['retention_seconds']=.3
    manager=JobManager(cfg,TestEngine)
    path=tmp_path/'audio.wav';path.write_bytes(b'test-only file')
    try:
        job=manager.submit(path,'en','en')
        wait_for(lambda:manager.get(job)['state']=='failed')
        assert manager.engine.restarts==1
        assert set(manager.get(job)['stages'].values())=={'skipped'}
        wait_for(lambda:not path.exists())
        assert job not in manager.jobs
    finally:manager.close()

def test_completed_retention(cfg,tmp_path):
    cfg['retention_seconds']=.2
    manager=JobManager(cfg,TestEngine)
    path=tmp_path/'audio.wav';path.write_bytes(b'test-only file')
    try:
        job=manager.submit(path,'fr','en')
        wait_for(lambda:manager.get(job)['state']=='running')
        manager.engine.outgoing.put({'event':'completed','id':job,'result':{'test_fixture':True}})
        wait_for(lambda:not path.exists())
        assert job not in manager.jobs
    finally:manager.close()

def test_duplicate_runtime_lock(cfg):
    import pytest
    manager=JobManager(cfg,TestEngine)
    try:
        with pytest.raises(RuntimeError):JobManager(cfg,TestEngine)
    finally:manager.close()
