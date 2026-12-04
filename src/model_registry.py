from threading import RLock
import importlib
from pathlib import Path
from .models.base import MissingAdapter, ModelAdapter, ModelNotAvailable

class ModelRegistry:
    """Owned exclusively by one dedicated inference process."""
    def __init__(self, config): self.config, self.instances = config, {}; self.lock = RLock()
    def get(self, name):
        with self.lock:
            return self._get(name)
    def _get(self, name):
        if name not in self.instances:
            cfg = dict(self.config['models'][name])
            factory = cfg.get('factory')
            if not factory: raise ModelNotAvailable(name + ': adapter not configured')
            if not cfg.get('bundled') and (not cfg.get('checkpoint') or not Path(cfg['checkpoint']).exists()):
                raise ModelNotAvailable(name + ': checkpoint missing')
            if cfg.get('device') == 'auto':
                try:
                    import torch
                    cfg['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
                except ImportError: cfg['device'] = 'cpu'
            module, cls = factory.split(':')
            adapter = getattr(importlib.import_module(module), cls)(cfg)
            if not isinstance(adapter, ModelAdapter): raise TypeError('Invalid adapter contract')
            try: adapter.load()
            except (ImportError, FileNotFoundError) as exc:
                adapter.unload()
                raise ModelNotAvailable(name + ': dependency or local artifact missing') from exc
            except Exception:
                adapter.unload()
                raise
            self.instances[name] = adapter
        return self.instances[name]
    def unload(self, name):
        with self.lock:
            self._unload(name)
    def _unload(self, name):
        model = self.instances.pop(name, None)
        if model: model.unload()
    def status(self):
        with self.lock:
            return self._status()
    def _status(self):
        result = {}
        for name, cfg in self.config['models'].items():
            if name in self.instances:
                result[name] = {**self.instances[name].health_check(), 'device': self.instances[name].config['device']}
            else:
                exists = bool(cfg.get('factory') and cfg.get('checkpoint') and Path(cfg['checkpoint']).exists())
                for required in ('backbone_config','source_dir'):
                    if cfg.get(required) and not Path(cfg[required]).exists(): exists = False
                if cfg.get('bundled'):
                    import importlib.util
                    exists = importlib.util.find_spec('silero_vad') is not None
                result[name] = {'status': 'not_loaded' if exists else 'unavailable', 'device': cfg['device']}
        return result
