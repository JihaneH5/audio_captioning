import sys, importlib.util, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import load_config
from src.model_registry import ModelRegistry
from src.models.llama import Llama
if __name__=='__main__':
    cfg=load_config()
    print(json.dumps({'python':sys.version,'dependencies':{name:importlib.util.find_spec(name) is not None for name in ['flask','numpy','scipy','soundfile','torch','transformers','silero_vad']},'models':ModelRegistry(cfg).status(),'llama':Llama(cfg['llama']).health_check()},indent=2))
