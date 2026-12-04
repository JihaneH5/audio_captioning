from .torch_adapter import TorchAdapter

class Adapter(TorchAdapter):
    def load(self):
        if self.loaded: return
        from transformers import AutoProcessor,WhisperForConditionalGeneration
        path = self.config['checkpoint']
        self.processor = AutoProcessor.from_pretrained(path,local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(path,local_files_only=True)
        self.finish_load()
    def predict(self,segments,language):
        import torch
        inputs = self.processor([s['samples'] for s in segments],sampling_rate=16000,return_tensors='pt',return_attention_mask=True)
        with torch.inference_mode():
            ids = self.model.generate(inputs.input_features.to(self.config['device']),attention_mask=inputs.attention_mask.to(self.config['device']),
                language=None if language == 'auto' else language,task='transcribe',do_sample=False,max_new_tokens=440)
        texts = self.processor.batch_decode(ids,skip_special_tokens=True)
        return [self.row(s,text=t.strip()) for s,t in zip(segments,texts)]
