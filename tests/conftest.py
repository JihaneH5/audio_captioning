import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
from config import load_config
@pytest.fixture
def cfg(tmp_path):
    config=load_config();config['runtime']=str(tmp_path/'runtime');config['qwen']['url']='http://127.0.0.1:1';config['qwen']['timeout']=.1
    return config
