import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
from config import load_config
@pytest.fixture
def cfg(tmp_path):
    config=load_config();config['runtime']=str(tmp_path/'runtime');config['llama']['url']='http://127.0.0.1:1';config['llama']['timeout']=.1
    for model in config['models'].values():
        model.update(factory=None,checkpoint=None,bundled=False)
        model.pop('source_dir',None)
        model.pop('backbone_config',None)
    return config
