"""Measure real requests only. Refuse unavailable models; never report mock timings."""
import argparse, hashlib, json, platform, statistics, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import load_config
from src.pipeline import Pipeline

def percentile(values,p):
    ordered=sorted(values);index=(len(ordered)-1)*p;lo=int(index);hi=min(lo+1,len(ordered)-1)
    return ordered[lo]+(ordered[hi]-ordered[lo])*(index-lo)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('audio');parser.add_argument('--runs',type=int,default=5);parser.add_argument('--output',default='runtime/outputs/benchmark.json');args=parser.parse_args()
    if args.runs<2:parser.error('Use at least two measured requests')
    cfg=load_config();cfg['low_memory']=False
    pipeline=Pipeline(cfg)
    if any(v['status']=='unavailable' for v in pipeline.registry.status().values()):parser.error('Model integrations/checkpoints missing; no AI benchmark generated')
    if pipeline.llama.health_check()['status']=='unavailable':parser.error('Llama unavailable')
    digest=hashlib.sha256(Path(args.audio).read_bytes()).hexdigest();rows=[]
    try:
        import torch
        gpu=torch.cuda.is_available()
        if gpu:torch.cuda.reset_peak_memory_stats()
    except ImportError:gpu=False
    for i in range(args.runs):
        pipeline.cache.clear() # warm-model measurements must not be evidence cache hits
        result=pipeline.run(args.audio,'en','en',lambda *x:None,digest)
        if any(state in ('failed','unavailable') for state in result['stages'].values()) or result['generation']!='generated_unverified':raise SystemExit('Incomplete inference; no benchmark summary written')
        rows.append({**result['performance'], 'warnings':result['evidence']['warnings']})
    cached=pipeline.run(args.audio,'en','fr',lambda *x:None,digest)['performance']
    warm=[r['total_seconds'] for r in rows[1:]]
    report={'hardware':platform.platform(),'config':cfg,'audio_sha256':digest,'cold_start_seconds':rows[0]['total_seconds'],'warm_median_seconds':statistics.median(warm),'warm_p95_seconds':percentile(warm,.95),'requests':rows,'cache_request':cached,'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated() if gpu else None,'limitations':['PyTorch memory excludes Ollama GPU allocation; use external GPU telemetry for total system memory.','No legacy comparison performed automatically.']}
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(report,indent=2))
    print('Measured benchmark saved:',path)
