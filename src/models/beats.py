"""FP32 inference using Jihane's original BEATsTagger."""
import sys
from pathlib import Path
from .torch_adapter import TorchAdapter
from .base import ModelNotAvailable

class Adapter(TorchAdapter):
    def load(self):
        if self.loaded: return
        source = Path(self.config.get('source_dir',''))
        if not (source/'BEATs.py').is_file(): raise ModelNotAvailable('Pinned BEATs source missing')
        sys.path.insert(0,str(source.resolve()))
        from .beats_architecture import BEATsTagger
        ckpt = self.checkpoint()
        self.labels = ckpt['labels']
        if len(self.labels)!=200 or len(set(self.labels))!=200: raise ValueError('Expected 200 unique labels')
        self.model = BEATsTagger(ckpt['beats_cfg'],200)
        self.model.load_state_dict(ckpt['model'],strict=True)
        self.finish_load()
    def predict(self,segments,language):
        import torch
        if any(len(s['samples'])!=160000 for s in segments): raise ValueError('Expected ten-second windows')
        with torch.inference_mode(),torch.autocast(self.config['device'],enabled=False):
            scores = self.model(self.tensor([s['samples'] for s in segments])).float().sigmoid().cpu().tolist()
        return [self.row(s,scores=dict(zip(self.labels,p))) for s,p in zip(segments,scores)]
