"""Dual-head inference following Jihane's run-1 notebook."""
from .torch_adapter import TorchAdapter
from .speech_preprocessing import age_input

class Adapter(TorchAdapter):
    def load(self):
        if self.loaded: return
        import torch
        from torch import nn
        from transformers import WavLMConfig, WavLMModel
        ckpt = self.checkpoint()
        self.age_labels,self.gender_labels = ckpt['age_classes'],ckpt['gender_classes']
        cfg = WavLMConfig.from_pretrained(self.config['backbone_config'],local_files_only=True)
        cfg.apply_spec_augment,cfg.layerdrop = False,0.0
        class AgeGenderModel(nn.Module):
            def __init__(self,na,ng):
                super().__init__()
                self.backbone = WavLMModel(cfg)
                self.layer_w = nn.Parameter(torch.zeros(cfg.num_hidden_layers+1))
                def head(n): return nn.Sequential(nn.Linear(cfg.hidden_size,256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,n))
                self.age_head,self.gender_head = head(na),head(ng)
            def forward(self,x):
                hs = torch.stack(self.backbone(x,output_hidden_states=True).hidden_states,0)
                h = (hs*self.layer_w.softmax(0).view(-1,1,1,1)).sum(0).mean(1)
                return self.age_head(h),self.gender_head(h)
        self.model = AgeGenderModel(len(self.age_labels),len(self.gender_labels))
        self.model.load_state_dict(ckpt['model'],strict=True)
        self.finish_load()
    def predict(self,segments,language):
        import torch
        values = [age_input(s['samples']) for s in segments]
        valid = [i for i,x in enumerate(values) if x is not None]
        rows = [self.row(s,status='skipped',reason='too_short_or_silent') for s in segments]
        if valid:
            with torch.inference_mode():
                ages,genders = self.model(self.tensor([values[i] for i in valid]))
                ages,genders = ages.softmax(-1).cpu().tolist(),genders.softmax(-1).cpu().tolist()
            for i,a,g in zip(valid,ages,genders):
                rows[i] = self.row(segments[i],age=dict(zip(self.age_labels,a)),gender=dict(zip(self.gender_labels,g)))
        return rows
