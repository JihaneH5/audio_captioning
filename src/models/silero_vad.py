from .torch_adapter import TorchAdapter

class Adapter(TorchAdapter):
    def load(self):
        if self.loaded: return
        from silero_vad import load_silero_vad
        self.model = load_silero_vad()
        self.finish_load()
    def predict(self,segments,language):
        import torch
        from silero_vad import get_speech_timestamps
        rows = []
        for s in segments:
            self.model.reset_states()
            with torch.inference_mode():
                stamps = get_speech_timestamps(torch.from_numpy(s['samples']).to(self.config['device']),self.model,
                    sampling_rate=16000,threshold=self.config['threshold'],min_speech_duration_ms=250,
                    min_silence_duration_ms=200,speech_pad_ms=30)
            rows.extend({'start':s['start']+v['start']/16000,'end':s['start']+v['end']/16000} for v in stamps)
        return rows
