"""Offline comparison on one saved evidence bundle; never used by the web worker."""
import argparse,copy,hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import load_config
from src.models.llm import LanguageModel
from src.fusion.caption_generator import generate
import requests

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('evidence',help='Downloaded analysis JSON or evidence JSON')
    parser.add_argument('--experiment',choices=['A','B'],required=True)
    parser.add_argument('--output',default='runtime/outputs/comparison.json')
    args=parser.parse_args()
    raw=Path(args.evidence).read_bytes();data=json.loads(raw);evidence=data.get('evidence',data)
    config=load_config()['llama'];rows=[]
    for model in ('llama3.1:8b','qwen2.5:3b'):
        supplied=copy.deepcopy(evidence)
        if args.experiment=='A' and model.startswith('qwen'):
            supplied={k:v for k,v in evidence.items() if k in ('whisper','input_language','duration_seconds')}
        cfg={**config,'model':model};llm=LanguageModel(cfg)
        if llm.health_check()['status']=='unavailable':raise SystemExit('Required comparison model unavailable: '+model)
        tick=time.perf_counter()
        try: result=generate(supplied,'en',llm)
        finally:
            response=requests.post(config['url'].rstrip('/')+'/api/generate',json={'model':model,'keep_alive':0},timeout=(5,30))
            response.raise_for_status()
        rows.append({'model':model,'seconds':time.perf_counter()-tick,'config':cfg,'result':result})
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps({'experiment':args.experiment,'source_sha256':hashlib.sha256(raw).hexdigest(),'runs':rows,'limitations':'Generation latency includes unload. No accuracy metrics or superiority inferred.'},indent=2),encoding='utf-8')
    print('Private comparison saved:',target)
if __name__=='__main__':main()
