from config import load_config
from src.pipeline import Pipeline, STAGES
from src.models.llama import Llama

def test_production_uses_llama_only(cfg):
    assert load_config()['llama']['model']=='llama3.1:8b'
    assert 'qwen' not in load_config()
    pipeline=Pipeline(cfg)
    assert isinstance(pipeline.llama,Llama)
    assert 'llama' in STAGES and 'qwen' not in STAGES
    assert not hasattr(pipeline,'qwen')
