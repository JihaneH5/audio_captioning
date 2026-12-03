"""Jihane HAMOUCHI: exact BEATsTagger from notebook cell 10."""
import random
import torch
import torch.nn as nn
from BEATs import BEATs, BEATsConfig

def spec_augment(fb, max_t=192, max_f=24):
    fb = fb.clone()
    B, T, F = fb.shape
    for i in range(B):
        t = random.randint(0, min(max_t, T - 1)); t0 = random.randint(0, T - t)
        f = random.randint(0, min(max_f, F - 1)); f0 = random.randint(0, F - f)
        fb[i, t0:t0 + t, :] = 0
        fb[i, :, f0:f0 + f] = 0
    return fb

class BEATsTagger(nn.Module):
    def __init__(self, beats_cfg, n_classes):
        super().__init__()
        cfg = BEATsConfig(dict(beats_cfg))
        cfg.finetuned_model = False
        cfg.layer_wise_gradient_decay_ratio = 1.0   # géré par l'optimiseur
        self.beats = BEATs(cfg)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(cfg.encoder_embed_dim, n_classes)

        beats, original = self.beats, self.beats.preprocess
        def preprocess(source, **kw):
            with torch.autocast("cuda", enabled=False):   # fbank en float32
                fb = original(source.float(), **kw)
            return spec_augment(fb) if beats.training else fb
        self.beats.preprocess = preprocess

    def forward(self, wave):
        x, _ = self.beats.extract_features(wave, padding_mask=None)
        return self.head(self.drop(x.mean(dim=1)))
