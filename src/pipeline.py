import hashlib, json, time, copy
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from .model_registry import ModelRegistry
from .models.base import ModelNotAvailable
from .models.llama import Llama
from .preprocessing import SR, read_audio, complement, split_intervals, beats_windows, batches
from .fusion.validation import validate_rows
from .fusion.evidence import filter_evidence
from .fusion.caption_generator import generate

STAGES = ['silero_vad','beats','wavlm','wav2vec2','whisper','llama','fusion']

class Pipeline:
    def __init__(self, config):
        self.config, self.registry, self.cache = config, ModelRegistry(config), {}
        self.llama = Llama(config['llama'])
    def execution_settings(self):
        settings = self.config.get('execution', {})
        workers = settings.get('audio_workers', 1)
        threads = settings.get('torch_threads', 4)
        if self.config['low_memory']:
            workers = 1
        try:
            import torch
            cuda = torch.cuda.is_available()
            if any(c['device'] == 'cuda' or (c['device'] == 'auto' and cuda)
                   for c in self.config['models'].values()):
                workers = 1
        except ImportError:
            pass
        return workers, threads

    def purge(self, audio_hash=None):
        now = time.monotonic()
        for key, value in list(self.cache.items()):
            if value['expires'] <= now or value['audio_hash'] == audio_hash: del self.cache[key]
    def key(self, audio_hash, language):
        settings = {k:v for k,v in self.config.items() if k not in ('llama','runtime','warmup')}
        return hashlib.sha256(json.dumps([audio_hash, language, settings],sort_keys=True).encode()).hexdigest()
    def run(self, path, input_language, output_language, progress, audio_hash, *, extract_only=False):
        start = time.perf_counter()
        self.purge()
        wave = read_audio(path, self.config['max_duration'])
        duration = len(wave)/SR
        key = self.key(audio_hash, input_language)
        times, states, warnings = {}, {}, []
        state_lock = RLock()
        workers, threads = self.execution_settings()
        def update(name,state):
            with state_lock:
                states[name] = state
                progress(name,state,dict(times),self.registry.status())
        def record_time(name,tick):
            with state_lock:
                times[name] = time.perf_counter()-tick
        if key in self.cache:
            evidence = copy.deepcopy(self.cache[key]['evidence'])
            for name in STAGES[:5]: update(name,'skipped')
            hit = True
        else:
            hit, raw, speech = False, {}, None
            def execute(name):
                nonlocal speech
                if name in ('wavlm','wav2vec2','whisper') and not speech:
                    update(name,'skipped'); return
                if name == 'beats' and self.config['sound_scope'] == 'non_speech' and speech is None:
                    warnings.append('BEATs non-speech analysis requires available VAD'); update(name,'skipped'); return
                update(name,'running')
                tick = time.perf_counter()
                try:
                    adapter = self.registry.get(name)
                    try:
                        import torch
                        context = torch.inference_mode()
                    except ImportError: context = nullcontext()
                    if name == 'silero_vad':
                        with context: rows = adapter.predict([{'samples':wave,'start':0.0,'end':duration}],input_language)
                        previous = 0
                        for row in rows:
                            if not (previous <= row['start'] < row['end'] <= duration): raise ValueError('Invalid VAD intervals')
                            previous = row['end']
                        speech = [(round(r['start']*SR),round(r['end']*SR)) for r in rows]
                        raw[name] = rows
                    else:
                        regions = ([(0,len(wave))] if self.config['sound_scope']=='all' else complement(speech,len(wave))) if name=='beats' else speech
                        size = SR * {'beats':10,'wavlm':5,'wav2vec2':3,'whisper':28}[name]
                        intervals = split_intervals(regions,size)
                        if name == 'beats':
                            intervals = [(a,b) for a,b in intervals if b-a>=SR or any(a==r[0] for r in regions)]
                        source_wave = read_audio(path,self.config['max_duration'],resampler='soxr') if name=='beats' else wave
                        segments = [{'samples':source_wave[a:b], 'start':a/SR,'end':b/SR} for a,b in intervals]
                        if name == 'beats':
                            for segment in segments: segment['samples'] = beats_windows(segment['samples'])[0]
                        raw[name] = []
                        for batch in batches(segments,self.config['models'][name]['batch_size']):
                            try:
                                import torch
                                guard = torch.inference_mode()
                            except ImportError: guard = nullcontext()
                            with guard: rows = adapter.predict(batch,input_language)
                            raw[name].extend(validate_rows(name, rows, batch))
                    record_time(name,tick)
                    update(name,'completed')
                except ModelNotAvailable:
                    warnings.append(name+': implementation or checkpoint unavailable')
                    record_time(name,tick); update(name,'unavailable')
                except Exception:
                    raw.pop(name,None)
                    if name == 'silero_vad': speech = None
                    warnings.append(name+': inference failed; evidence omitted')
                    record_time(name,tick); update(name,'failed')
                    self.registry.unload(name)
                finally:
                    if self.config['low_memory']: self.registry.unload(name)
                    update(name,states[name])
            execute('silero_vad')
            # Silero can alter PyTorch's process-wide CPU thread setting at load.
            # Set our budget once here, before any concurrent prediction starts.
            try:
                import torch
                torch.set_num_threads(threads)
            except ImportError:
                pass
            if workers == 1:
                for name in STAGES[1:5]: execute(name)
            else:
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='audio') as pool:
                    # Start the longest branch first so shorter models overlap it.
                    futures = [pool.submit(execute,name) for name in ('whisper','beats','wavlm','wav2vec2')]
                    for future in futures: future.result()
            # Preserve original evidence order, regardless of completion order.
            raw = {name:raw[name] for name in STAGES[:5] if name in raw}
            warnings.sort()
            evidence = filter_evidence(raw,self.config['models'])
            evidence.update(warnings=list(warnings),input_language=input_language,duration_seconds=duration)
            if 'beats' in raw and not self.config['models']['beats'].get('thresholds'):
                evidence['warnings'].append('BEATs uses an unvalidated global threshold; optimized per-class thresholds have not been supplied')
            evidence['non_speech_intervals'] = None if speech is None else [{'start':a/SR,'end':b/SR} for a,b in complement(speech,len(wave))]
            # Do not cache missing/failed evidence: later installation must take effect immediately.
            if not warnings:
                self.cache[key] = {'expires':time.monotonic()+self.config['cache_ttl'],'audio_hash':audio_hash,'evidence':copy.deepcopy(evidence)}
                while len(self.cache)>32: self.cache.pop(next(iter(self.cache)))
        acoustic_seconds = time.perf_counter()-start
        if extract_only:
            return {'analysis_scope':'acoustic_only','evidence':evidence,'stages':states,
                    'performance':{'acoustic_seconds':acoustic_seconds,'per_model_seconds':times,
                                   'cache_hit':hit,'audio_workers':workers,'torch_threads':threads}}
        update('llama','running'); tick = time.perf_counter()
        caption = generate(evidence,output_language,self.llama)
        times['llama'] = time.perf_counter()-tick
        update('llama','completed' if caption['generation']=='generated_unverified' else caption.get('llm_state','failed'))
        update('fusion','running'); tick = time.perf_counter()
        result = {'evidence':evidence, **caption, 'output_language':output_language}
        times['fusion'] = time.perf_counter()-tick
        update('fusion','completed')
        elapsed = time.perf_counter()-start
        result['performance'] = {'total_seconds':elapsed,'per_model_seconds':times,'real_time_factor':elapsed/duration,'cache_hit':hit,'models':self.registry.status(),'acoustic_seconds':acoustic_seconds,'audio_workers':workers,'torch_threads':threads}
        result['stages'] = states
        return result
