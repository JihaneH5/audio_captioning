import json
import requests
from .base import ModelNotAvailable
from ..fusion.validation import CAPTION_SCHEMA, validate_caption

class Qwen:
    def __init__(self, config): self.config, self.model, self.tokenizer = config, None, None
    def load(self):
        if self.config['backend'] == 'transformers' and self.model is None:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            path = self.config.get('local_path')
            if not path: raise ModelNotAvailable('Qwen local_path is required')
            self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True).eval()
    def predict(self, messages):
        cfg = self.config
        if cfg['backend'] == 'ollama':
            response = requests.post(cfg['url'].rstrip('/')+'/api/chat', json={
                'model':cfg['model'],'messages':messages,'stream':False,'format':CAPTION_SCHEMA,
                'keep_alive':cfg['keep_alive'],'options':{'temperature':0,'num_predict':cfg['max_tokens']}},
                timeout=(5,cfg['timeout']))
            response.raise_for_status()
            text = response.json()['message']['content']
        elif cfg['backend'] == 'transformers':
            import torch
            self.load()
            inputs = self.tokenizer.apply_chat_template(messages,add_generation_prompt=True,return_tensors='pt')
            with torch.inference_mode():
                result = self.model.generate(inputs,max_new_tokens=cfg['max_tokens'],do_sample=False)
            text = self.tokenizer.decode(result[0,inputs.shape[-1]:],skip_special_tokens=True)
        else: raise ValueError('Unknown Qwen backend')
        return validate_caption(json.loads(text))
    def health_check(self):
        if self.config['backend'] == 'transformers': return {'status':'ready' if self.model is not None else 'not_loaded'}
        try:
            r = requests.get(self.config['url'].rstrip('/')+'/api/tags',timeout=2); r.raise_for_status()
            names = [m['name'] for m in r.json()['models']]
            return {'status':'available' if self.config['model'] in names else 'unavailable'}
        except (requests.RequestException, KeyError, ValueError): return {'status':'unavailable'}
    def unload(self): self.model, self.tokenizer = None, None
