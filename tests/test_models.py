"""Registry contract tests; no real trained model is represented here."""
import pytest
from src.model_registry import ModelRegistry
from src.models.base import ModelAdapter,ModelNotAvailable

class FixtureAdapter(ModelAdapter):
    loads=0
    def load(self):type(self).loads+=1;self.loaded=True
    def predict(self,segments,language):raise NotImplementedError('Software fixture only')

def test_persistent_registry(cfg,tmp_path):
    artifact=tmp_path/'test-checkpoint';artifact.write_text('test fixture, not weights')
    cfg['models']['beats'].update(factory='test_models:FixtureAdapter',checkpoint=str(artifact),device='cpu')
    FixtureAdapter.loads=0;registry=ModelRegistry(cfg)
    first=registry.get('beats');assert registry.get('beats') is first
    assert FixtureAdapter.loads==1;assert registry.status()['beats']['status']=='ready'
    registry.unload('beats');assert not first.loaded
    assert registry.status()['beats']['status']=='not_loaded'

def test_missing_checkpoint(cfg):
    cfg['models']['beats'].update(factory='test_models:FixtureAdapter',checkpoint='nonexistent-test-checkpoint')
    with pytest.raises(ModelNotAvailable):ModelRegistry(cfg).get('beats')
