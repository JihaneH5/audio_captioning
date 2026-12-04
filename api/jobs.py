import copy, hashlib, logging, threading, time, uuid
from collections import deque
from pathlib import Path
from queue import Empty
from src.engine import Engine
from src.pipeline import STAGES
from .validators import APIError

class JobManager:
    def __init__(self, config, engine_factory=Engine):
        self.config, self.lock = config, threading.RLock()
        self.jobs, self.pending, self.active = {}, deque(), None
        from src.model_registry import ModelRegistry
        self.models = ModelRegistry(config).status()
        self.models['llama'] = {'status':'checking'}
        self.root = Path(config['runtime']); (self.root/'uploads').mkdir(parents=True,exist_ok=True)
        for name in ('outputs','cache'): (self.root/name).mkdir(exist_ok=True)
        # OS lock prevents accidental duplicate web workers/model copies for this runtime.
        self.guard = (self.root/'engine.lock').open('a+b'); self.guard.seek(0); self.guard.write(b'0'); self.guard.flush(); self.guard.seek(0)
        try:
            if __import__('os').name == 'nt':
                import msvcrt
                msvcrt.locking(self.guard.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.guard.close(); raise RuntimeError('Use one web process with threaded serving; this runtime already has an engine')
        # Private temporary uploads are not resumable after a process restart.
        for path in (self.root/'uploads').glob('*'):
            if path.is_file(): path.unlink()
        try: self.engine = engine_factory(config)
        except Exception:
            self.guard.close(); raise
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self._loop,daemon=True); self.thread.start()
    def submit(self, path, input_language, output_language):
        with self.lock:
            if len(self.pending)+(self.active is not None) >= self.config['queue_capacity']:
                raise APIError('Inference queue is full',429)
            job = uuid.uuid4().hex
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            now = time.monotonic()
            self.jobs[job] = {'id':job,'state':'pending','created':now,'updated':now,'path':str(path),'hash':digest,
                'input_language':input_language,'output_language':output_language,'stages':{s:'pending' for s in STAGES},'kind':'analyze'}
            self.pending.append(job)
            return job
    def get(self, job):
        with self.lock:
            if job not in self.jobs: raise APIError('Job not found',404)
            return copy.deepcopy(self.jobs[job])
    def status(self,job):
        result = self.get(job)
        return {k:v for k,v in result.items() if k not in ('path','hash','result','kind','created','updated','started')}
    def caption(self,job,language):
        with self.lock:
            item = self.jobs.get(job)
            if not item: raise APIError('Job not found',404)
            if item['state']!='completed': raise APIError('Job is not completed',409)
            if len(self.pending)+(self.active is not None)>=self.config['queue_capacity']: raise APIError('Inference queue is full',429)
            item.update(kind='caption',output_language=language,state='pending',updated=time.monotonic())
            item['stages']['llama']='pending'; item['stages']['fusion']='pending'
            self.pending.append(job)
    def delete(self,job):
        with self.lock:
            item = self.jobs.pop(job,None)
            if not item: raise APIError('Job not found',404)
            self.pending = deque(x for x in self.pending if x!=job)
            # Restart clears all in-memory evidence, including shared audio hashes.
            if self.active is not None:
                active = self.jobs.get(self.active)
                if active:
                    active.update(state='failed',error='Worker reset for private data deletion',updated=time.monotonic())
                    self._fail_stages(active)
                self.active = None
            self.engine.restart()
            Path(item['path']).unlink(missing_ok=True)
    def _loop(self):
        while not self.closed.wait(.1):
            with self.lock:
                now = time.monotonic()
                expired = [j for j,v in self.jobs.items() if v['state'] in ('completed','failed') and now-v['updated']>self.config['retention_seconds']]
                for j in expired:
                    item = self.jobs.pop(j); Path(item['path']).unlink(missing_ok=True)
                    # Cache TTL is independently enforced before every inference.
                if self.active:
                    item = self.jobs[self.active]
                    if now-item['started']>self.config['job_timeout'] or not self.engine.process.is_alive():
                        item.update(state='failed',error='Inference timeout or worker exit',updated=now)
                        self._fail_stages(item)
                        self.engine.restart(); self.active=None
                while True:
                    try: event = self.engine.outgoing.get_nowait()
                    except Empty: break
                    if event['event']=='models':
                        self.models.update(event['models']); continue
                    item = self.jobs.get(event['id'])
                    if not item or event['id']!=self.active: continue
                    if event['event']=='progress':
                        item['stages'][event['stage']]=event['state']; item['times']=event['times']; self.models.update(event['models'])
                    elif event['event'] in ('completed','failed'):
                        item.update(state=event['event'],updated=now)
                        if 'result' in event: item['result']=event['result']
                        if 'error' in event:
                            item['error']=event['error']; self._fail_stages(item)
                        self.active=None
                if self.active is None and self.pending:
                    job = self.pending.popleft(); item = self.jobs[job]
                    item.update(state='running',started=now)
                    self.active=job
                    self.engine.incoming.put(copy.deepcopy(item))
    @staticmethod
    def _fail_stages(item):
        for name,state in item['stages'].items():
            if state=='running': item['stages'][name]='failed'
            elif state=='pending': item['stages'][name]='skipped'
    def close(self):
        if self.closed.is_set(): return
        self.closed.set(); self.thread.join(timeout=2)
        with self.lock:
            self.engine.stop()
            for item in self.jobs.values(): Path(item['path']).unlink(missing_ok=True)
            self.guard.close()
