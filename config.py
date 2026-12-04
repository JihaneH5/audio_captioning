import json, os
from pathlib import Path
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parent

def load_config():
    load_dotenv(ROOT / '.env')
    path = Path(os.getenv('CAPTION_CONFIG', ROOT / 'configs/inference.example.json'))
    cfg = json.loads(path.read_text(encoding='utf-8'))
    if cfg['sample_rate'] != 16000 or cfg['beats_window_seconds'] != 10:
        raise ValueError('Validated preprocessing requires 16 kHz and 10-second BEATs windows')
    if cfg.get('beats_resampler','soxr_HQ') != 'soxr_HQ':
        raise ValueError('BEATs reference uses soxr HQ resampling')
    if cfg['sound_scope'] not in ('all', 'non_speech'):
        raise ValueError('Invalid sound_scope')
    for key in ('max_duration', 'max_upload_mb', 'queue_capacity', 'job_timeout', 'retention_seconds', 'cache_ttl'):
        if cfg[key] <= 0: raise ValueError(key + ' must be positive')
    execution = cfg.get('execution', {})
    for key, maximum in (('audio_workers', 4), ('torch_threads', 32)):
        value = execution.get(key, 1 if key == 'audio_workers' else 4)
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError('Invalid execution.' + key)
    for model in cfg['models'].values():
        if not isinstance(model['batch_size'],int) or model['batch_size'] < 1: raise ValueError('Invalid batch size')
        if model['device'] not in ('auto','cpu','cuda'): raise ValueError('Invalid device')
        if not 0 <= model['threshold'] <= 1: raise ValueError('Invalid threshold')
        if any(not 0 <= t <= 1 for t in model.get('thresholds',{}).values()): raise ValueError('Invalid class threshold')
    if cfg['models']['beats'].get('precision') != 'float32':
        raise ValueError('BEATs requires validated FP32 reference inference')
    for model in cfg['models'].values():
        for key in ('checkpoint','backbone_config','source_dir'):
            if model.get(key) and not Path(model[key]).is_absolute():
                model[key] = str((ROOT / model[key]).resolve())
    cfg['runtime'] = str(Path(os.getenv('CAPTION_RUNTIME', ROOT / 'runtime')).resolve())
    return cfg
