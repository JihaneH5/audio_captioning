"""Dedicated, killable inference process. No models are loaded by Flask threads."""
import multiprocessing as mp
from queue import Empty
from .pipeline import Pipeline

def worker(config, incoming, outgoing):
    pipeline = Pipeline(config)
    for name in config.get('warmup',[]):
        try: pipeline.registry.get(name)
        except Exception: pass
        finally:
            if config['low_memory']: pipeline.registry.unload(name)
    outgoing.put({'event':'models','models':{**pipeline.registry.status(),'llama':pipeline.llama.health_check()}})
    while True:
        try: command = incoming.get(timeout=1)
        except Empty:
            pipeline.purge(); continue
        if command is None: return
        if command['kind'] == 'purge': pipeline.purge(command['hash']); continue
        job = command['id']
        def progress(stage,state,times,models):
            outgoing.put({'id':job,'event':'progress','stage':stage,'state':state,'times':times,'models':models})
        try:
            outgoing.put({'id':job,'event':'started'})
            if command['kind']=='caption':
                from .fusion.caption_generator import generate
                import time
                tick = time.perf_counter()
                result = dict(command['result'])
                result.pop('llm_state', None)
                progress('llama','running',{},pipeline.registry.status())
                result.update(generate(result['evidence'],command['output_language'],pipeline.llama))
                elapsed = time.perf_counter()-tick
                state = 'completed' if result['generation']=='generated_unverified' else result.get('llm_state','failed')
                progress('llama',state,{'llama':elapsed},pipeline.registry.status())
                progress('fusion','completed',{'llama':elapsed},pipeline.registry.status())
                result['output_language'] = command['output_language']
                result['caption_regeneration'] = {'seconds':elapsed,'reused_evidence':True}
                result['stages']['llama'] = state
            else:
                result = pipeline.run(command['path'],command['input_language'],command['output_language'],progress,command['hash'])
            outgoing.put({'event':'models','models':{**pipeline.registry.status(),'llama':pipeline.llama.health_check()}})
            outgoing.put({'id':job,'event':'completed','result':result})
        except Exception:
            outgoing.put({'id':job,'event':'failed','error':'Inference failed; inspect configuration and trusted adapter contracts'})

class Engine:
    def __init__(self, config):
        self.config = config
        self.ctx = mp.get_context('spawn')
        self.start()
    def start(self):
        self.incoming, self.outgoing = self.ctx.Queue(1), self.ctx.Queue()
        self.process = self.ctx.Process(target=worker,args=(self.config,self.incoming,self.outgoing),daemon=True)
        self.process.start()
    def stop(self):
        if self.process.is_alive(): self.process.terminate()
        self.process.join(timeout=5)
        self.incoming.close(); self.outgoing.close()
    def restart(self): self.stop(); self.start()
