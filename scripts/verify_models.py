"""Load real local checkpoints strictly; no training or fabricated predictions."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import load_config
from src.model_registry import ModelRegistry

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',default=['silero_vad','beats','wavlm','wav2vec2','whisper'])
    args=parser.parse_args()
    registry=ModelRegistry(load_config());result={};failed=False
    for name in args.models:
        if name not in registry.config['models']:parser.error('Unknown model: '+name)
        try:
            model=registry.get(name)
            result[name]=model.health_check()
        except Exception as exc:
            failed=True
            result[name]={'status':'failed','error_type':type(exc).__name__,'message':str(exc)}
        finally:registry.unload(name)
    print(json.dumps(result,indent=2))
    return 1 if failed else 0

if __name__=='__main__':raise SystemExit(main())
