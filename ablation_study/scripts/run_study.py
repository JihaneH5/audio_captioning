"""Pilot, configuration freeze and resumable real-inference study execution."""
import argparse,hashlib,json,sys,time,platform,os,importlib.metadata
from pathlib import Path
from core import ROOT,REPO,VARIANTS,Extractor,make_report,generate,prompt,dump,hash_file
sys.path.insert(0,str(REPO))
from config import load_config
import requests

def configuration():
    web=load_config();models=web['models']
    for cfg in models.values():
        cfg.update(device='cpu',batch_size=1)
        for key in ('checkpoint','backbone_config','source_dir'):
            if cfg.get(key):cfg[key]=Path(cfg[key]).relative_to(REPO).as_posix()
    models['beats'].update(threshold=.3,thresholds={},thresholds_status='original_global_0.3')
    return dict(implementation_sha256=hash_file(ROOT/'scripts/core.py'),schema=1,input_language='en',output_language='en',sound_scope='all',beats_threshold=.3,torch_threads=4,models=models,ollama_url='http://localhost:11434',llama_model='llama3.1:8b',qwen_model='qwen2.5:3b',temperature=0,num_ctx=4096,stream=False,format='json',timeout=900,source_sha256=hash_file(ROOT/'vendor/audio_captioning_final.py'),manifest_sha256=hash_file(ROOT/'manifest.json'),variant_protocol='v1',raw_schema=1)

def run(split,pilot=False,freeze=False):
    cfg=configuration();frozen=ROOT/'frozen_config.json'
    if frozen.exists():
        old=json.loads(frozen.read_text());assert cfg==old['configuration'],'Config/source/dataset changed after freeze'
    elif split=='test':raise RuntimeError('Run pilot and freeze before test data inference')
    tags=requests.get(cfg['ollama_url']+'/api/tags',timeout=10).json()['models'];digests={x['name']:x['digest'] for x in tags}
    for name in ('llama3.1:8b','qwen2.5:3b'):assert name in digests,name+' missing'
    if frozen.exists():
        saved=json.loads(frozen.read_text())
        assert all(digests.get(k)==v for k,v in saved['ollama_digests'].items()),'Ollama version changed'
        for path,digest in saved['artifact_hashes'].items():
            assert hash_file(REPO/path)==digest,'Frozen model artifact changed: '+path
    key=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    records=[r for r in json.loads((ROOT/'manifest.json').read_text()) if r['split']==split]
    if pilot:records=records[:3]
    extractor=Extractor(cfg);cache={};output=ROOT/'results'/('pilot' if pilot else split)
    for r in records:
        aid=r['audio_id'];path=ROOT/r['file_path'];assert hash_file(path)==r['sha256']
        cache[aid]={}
        for mode in ('normal','no_vad'):
            cp=ROOT/'cache'/key/(aid+'_'+mode+'.json')
            if not cp.exists():
                print('EXTRACT',aid,mode,flush=True)
                try:
                    value=extractor.run(path,no_vad=mode=='no_vad');dump(cp,value)
                except Exception as exc:
                    dump(ROOT/'results'/'errors'/(aid+'_'+mode+'.json'),dict(audio_id=aid,mode=mode,error_type=type(exc).__name__,message=str(exc),config_hash=key))
                    raise
            cache[aid][mode]=json.loads(cp.read_text())
            evidence_path=ROOT/'results'/'evidence'/(aid+'_'+mode+'.json')
            if not evidence_path.exists():dump(evidence_path,dict(audio_id=aid,config_hash=key,audio_sha256=r['sha256'],**cache[aid][mode]))
            else:assert json.loads(evidence_path.read_text())['config_hash']==key,'Evidence config mismatch'
    # Release acoustic models before running the larger LLM.
    for name in cfg['models']:extractor.registry.unload(name)
    for variant in VARIANTS:
        for r in records:
            aid=r['audio_id'];destination=output/variant/(aid+'.json')
            if destination.exists():
                existing=json.loads(destination.read_text());assert existing['config_hash']==key
                continue
            report=make_report(cache[aid]['normal'],variant,cfg,cache[aid]['no_vad'])
            messages,_=prompt(report,variant)
            model=cfg['qwen_model'] if variant in ('A8','B1') else cfg['llama_model']
            # Exact requests can be reused; style always depends on this report, so
            # cache only full report+variant family+generation configuration.
            gen_key=hashlib.sha256(json.dumps([key,model,report,messages,variant=='A10'],sort_keys=True).encode()).hexdigest()
            gp=ROOT/'cache'/'generations'/(gen_key+'.json');reuse=gp.exists()
            tick=time.perf_counter()
            if reuse:generated=json.loads(gp.read_text())
            else:
                print('GENERATE',variant,aid,flush=True);generated=generate(report,variant,cfg);dump(gp,generated)
            record=dict(audio_id=aid,variant=variant,split=split,config_hash=key,audio_sha256=r['sha256'],category=r['category'],duration_seconds=r['duration'],report=report,**generated,
                        request_cache_hit=reuse,observed_run_seconds=time.perf_counter()-tick,acoustic_cache_key=key,raw_timings=cache[aid]['normal']['per_model_seconds'],no_vad_timings=cache[aid]['no_vad']['per_model_seconds'])
            dump(destination,record);print('SAVED',variant,aid,record['generation'],round(record['seconds'],2),flush=True)
    if freeze:
        results=[json.loads(p.read_text()) for p in output.glob('*/*.json')]
        assert len(results)==len(records)*10,'Missing tuning results'
        assert all(r['generation'] in ('generated_unverified','deterministic_template','factual_template_llm_failed') for r in results),'Unknown generation state'
        review=json.loads((ROOT/'pilot_validation.json').read_text())
        assert review['completed']==30 and review['checks_passed'],'Pilot audit required before freeze'
        artifacts={}
        for c in cfg['models'].values():
            for field in ('checkpoint','backbone_config','source_dir'):
                if not c.get(field):continue
                path=REPO/c[field]
                for f in ([path] if path.is_file() else path.rglob('*')):
                    if f.is_file() and f.suffix in ('.pt','.pth','.safetensors','.bin','.json','.py'):
                        artifacts[f.relative_to(REPO).as_posix()]=hash_file(f)
        for f in (REPO/'src/models').glob('*.py'):artifacts[f.relative_to(REPO).as_posix()]=hash_file(f)
        artifacts['ablation_study/scripts/run_study.py']=hash_file(Path(__file__))
        weights={name:hash_file(REPO/c['checkpoint']) for name,c in cfg['models'].items() if c.get('checkpoint') and (REPO/c['checkpoint']).is_file()}
        dump(frozen,dict(configuration=cfg,ollama_digests=digests,checkpoint_hashes=weights,artifact_hashes=artifacts,hardware=dict(platform=platform.platform(),processor=platform.processor(),logical_cpus=os.cpu_count(),python=sys.version,device='cpu',peak_gpu_memory_bytes=None),package_versions={name:importlib.metadata.version(name) for name in ['torch','transformers','numpy','scipy','soundfile','silero-vad','requests']},tuning_results=len(results),tuning_fallbacks=sum(r['generation']=='factual_template_llm_failed' for r in results),pilot_review=review,selection='Original 0.3 threshold retained; no model-based labels or test data used for tuning',human_verification='pending: references, audibility, and caption quality; no human ratings fabricated'))
        print('CONFIGURATION FROZEN',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['tuning','test'],default='tuning');p.add_argument('--pilot',action='store_true');p.add_argument('--freeze',action='store_true');a=p.parse_args();run(a.split,a.pilot,a.freeze)
