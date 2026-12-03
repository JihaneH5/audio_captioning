"""Jihane HAMOUCHI: exact run-1 architecture from notebook cell 12."""
import torch
import torch.nn as nn
from transformers import WavLMModel
MODEL_NAME = "microsoft/wavlm-base-plus"

class AgeGenderModel(nn.Module):
    def __init__(self, n_age, n_gender):
        super().__init__()
        self.backbone = WavLMModel.from_pretrained(
            MODEL_NAME,
            apply_spec_augment=True,
            mask_time_prob=0.05,
            layerdrop=0.0,                                # FIX: no random layer skipping
        )
        self.backbone.freeze_feature_encoder()            # freeze the CNN front-end
        L, H = self.backbone.config.num_hidden_layers + 1, self.backbone.config.hidden_size
        self.layer_w = nn.Parameter(torch.zeros(L))       # learnable weighted sum of layers
        mk = lambda n: nn.Sequential(nn.Linear(H, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, n))
        self.age_head, self.gender_head = mk(n_age), mk(n_gender)

    def forward(self, x):
        hs = torch.stack(self.backbone(x, output_hidden_states=True).hidden_states, 0)
        w = torch.softmax(self.layer_w[:hs.size(0)], 0).view(-1, 1, 1, 1)   # FIX: slice
        h = (hs * w).sum(0).mean(1)                       # mean-pool over time
        return self.age_head(h), self.gender_head(h)
