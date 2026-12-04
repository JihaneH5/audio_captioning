"""Matched real acoustic inference timings; never runs or mocks the LLM."""
import argparse,copy,hashlib,json,sys,platform
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import load_config
from src.pipeline import Pipeline

def difference(a,b):
    if isinstance(a,dict):
        if a.keys()!=b.keys():raise ValueError('Evidence keys changed')
        return max([difference(a[k],b[k]) for k in a] or [0])
    if isinstance(a,list):
        if len(a)!=len(b):raise ValueError('Evidence row count changed')
        return max([difference(x,y) for x,y in zip(a,b)] or [0])
    if isinstance(a,float) and isinstance(b,(float,int)):return abs(a-b)
    if a!=b:raise ValueError('Transcript, label, timestamp or evidence metadata changed')
    return 0

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('audio');parser.add_argument('--output',default='runtime/outputs/concurrency.json');args=parser.parse_args()
    cfg=load_config();cfg['low_memory']=False;p=Pipeline(cfg)
    # Preload once to compare warm inference without checkpoint disk-cache bias.
    for name in cfg['models']:p.registry.get(name)
    digest=hashlib.sha256(Path(args.audio).read_bytes()).hexdigest();results=[];reference=None
    for workers,threads in [(1,1),(1,4),(2,2),(1,4)]:
        cfg['execution']={'audio_workers':workers,'torch_threads':threads};p.cache.clear()
        r=p.run(args.audio,'auto','en',lambda *a:None,digest,extract_only=True)
        if any(v in ('failed','unavailable') for v in r['stages'].values()):raise RuntimeError('Acoustic model failure; no speedup claim')
        if reference is None:reference=copy.deepcopy(r['evidence'])
        delta=difference(reference,r['evidence'])
        if delta>1e-4:raise RuntimeError('Evidence consistency tolerance exceeded: '+str(delta))
        item={**r['performance'],'max_absolute_evidence_difference':delta};results.append(item);print(json.dumps(item),flush=True)
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps({'audio_sha256':digest,'hardware':platform.platform(),'python':sys.version,'model_versions':{k:v.get('version') for k,v in cfg['models'].items()},'runs':results,'scope':'Warm acoustic inference only; no LLM, cache cleared, identical loaded checkpoints and recording. Not a full-system benchmark.'},indent=2),encoding='utf-8')
