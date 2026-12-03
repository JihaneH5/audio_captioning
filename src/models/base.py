from abc import ABC, abstractmethod

class ModelNotAvailable(RuntimeError): pass

class ModelAdapter(ABC):
    """Trusted, administrator-installed adapter. predict accepts a list of segments."""
    def __init__(self, config): self.config, self.loaded = config, False
    @abstractmethod
    def load(self): pass
    @abstractmethod
    def predict(self, segments, language): pass
    def health_check(self): return {'status': 'ready' if self.loaded else 'not_loaded'}
    def unload(self): self.loaded = False

class MissingAdapter(ModelAdapter):
    def load(self): raise ModelNotAvailable('Model implementation/checkpoint not integrated')
    def predict(self, segments, language): raise ModelNotAvailable('Model not integrated')
    def health_check(self): return {'status': 'unavailable', 'reason': 'Awaiting trusted team adapter and checkpoint'}
