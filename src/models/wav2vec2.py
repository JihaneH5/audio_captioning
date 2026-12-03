"""CREMA-D speaker-independent classifier from Jihane's notebook."""
from .torch_adapter import TorchAdapter
from .speech_preprocessing import emotion_input

class Adapter(TorchAdapter):
    def load(self):
        if self.loaded: return
        from transformers import Wav2Vec2Config,Wav2Vec2ForSequenceClassification
        ckpt = self.checkpoint()
        self.labels = ckpt['labels']
        if self.labels != ['angry','disgust','fear','happy','neutral','sad']: raise ValueError('Unexpected CREMA-D class order')
        cfg = Wav2Vec2Config.from_pretrained(self.config['backbone_config'],local_files_only=True)
        cfg.num_labels,cfg.problem_type = len(self.labels),'single_label_classification'
        self.model = Wav2Vec2ForSequenceClassification(cfg)
        self.model.load_state_dict(ckpt['model_state_dict'],strict=True)
        self.finish_load()
    def predict(self,segments,language):
        import torch
        valid = [i for i,s in enumerate(segments) if len(s['samples'])>=8000]
        rows = [self.row(s,status='skipped',reason='too_short') for s in segments]
        if valid:
            with torch.inference_mode():
                scores = self.model(self.tensor([emotion_input(segments[i]['samples']) for i in valid])).logits.softmax(-1).cpu().tolist()
            for i,p in zip(valid,scores): rows[i] = self.row(segments[i],scores=dict(zip(self.labels,p)))
        return rows
