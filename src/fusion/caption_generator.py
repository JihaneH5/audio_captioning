from .prompts import messages

def fallback(evidence, language):
    fr = language == 'fr'
    sounds = sorted({k for row in evidence.get('beats',[]) for k in row.get('scores',{})})
    text = ('Sons détectés : ' if fr else 'Detected sounds: ') + ', '.join(sounds) + '.' if sounds else ('Aucun son identifié avec suffisamment de confiance.' if fr else 'No sounds identified with sufficient confidence.')
    speech = evidence.get('silero_vad')
    if speech is not None:
        text += (' Parole détectée.' if fr else 'Speech detected.') if speech else (' Aucune parole détectée.' if fr else 'No speech detected.')
    if evidence.get('warnings'): text += ' Analyse incomplète.' if fr else ' Analysis incomplete.'
    return {'caption':text,'semantic_context':'','textual_tone':'','generation':'factual_fallback'}

def generate(evidence, language, qwen):
    if language not in ('fr','en'): raise ValueError('Unsupported language')
    state = 'failed'
    for _ in range(min(2, qwen.config.get('retries',1)+1)):
        try: return {**qwen.predict(messages(evidence, language)), 'generation':'generated_unverified'}
        except Exception as exc:
            from requests import ConnectionError, Timeout
            from ..models.base import ModelNotAvailable
            state = 'unavailable' if isinstance(exc,(ConnectionError,Timeout,ModelNotAvailable)) else 'failed'
    return {**fallback(evidence, language), 'qwen_state':state}
