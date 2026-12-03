from pathlib import Path
import numpy as np
from .base import ModelAdapter, ModelNotAvailable

class TorchAdapter(ModelAdapter):
    def __init__(self, config):
        super().__init__(config)
        self.model = self.processor = None
    def checkpoint(self):
        import torch
        path = Path(self.config.get('checkpoint') or '')
        if not path.is_file(): raise ModelNotAvailable('Local checkpoint missing')
        return torch.load(path,map_location='cpu',weights_only=True)
    def finish_load(self):
        self.model.to(self.config['device']).float().eval()
        self.loaded = True
    def tensor(self, values):
        import torch
        return torch.from_numpy(np.stack(values).astype(np.float32)).to(self.config['device'])
    def unload(self):
        self.model = self.processor = None
        super().unload()
    @staticmethod
    def row(segment, **values):
        return dict(start=segment['start'],end=segment['end'],**values)
