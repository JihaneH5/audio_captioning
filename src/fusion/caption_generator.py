import logging
import jsonschema
from requests import RequestException
from ..models.base import ModelNotAvailable

logger = logging.getLogger(__name__)
from .prompts import messages
from .hybrid_caption import (
    hybrid_messages,
    verify_caption,
    hybrid_fallback,
)


def fallback(evidence, language):
    fr = language == 'fr'
    sounds = sorted({k for row in evidence.get('beats',[]) for k in row.get('scores',{})})
    text = ('Sons détectés : ' if fr else 'Detected sounds: ') + ', '.join(sounds) + '.' if sounds else ('Aucun son identifié avec suffisamment de confiance.' if fr else 'No sounds identified with sufficient confidence.')
    speech = evidence.get('silero_vad')
    if speech is not None:
        text += (' Parole détectée.' if fr else 'Speech detected.') if speech else (' Aucune parole détectée.' if fr else 'No speech detected.')
    if evidence.get('warnings'): text += ' Analyse incomplète.' if fr else ' Analysis incomplete.'
    return {'caption':text,'semantic_context':'','text_context':'','textual_tone':'','generation':'factual_fallback'}

def generate(evidence, language, llm):
    if language not in ('fr','en'): raise ValueError('Unsupported language')
    has_transcript = any(row.get('text', '').strip() for row in evidence.get('whisper', []))
    has_sounds = any(row.get('scores') for row in evidence.get('beats', []))
    if not has_transcript and not has_sounds and not evidence.get('silero_vad'):
        return {**fallback(evidence, language), 'llm_state': 'skipped'}
    reference = llm.config.get('prompt_profile') == 'integration_script'
    report = None
    template = None

    if reference:
        from . import reference_bridge
        report = reference_bridge.report_from_evidence(evidence)
        _, template = hybrid_messages(report, language)

    state = 'failed'
    for attempt in range(min(2, llm.config.get('retries', 1) + 1)):
        try:
            from . import reference_bridge
            if reference:
                prompt, template = hybrid_messages(report, language)
            else:
                prompt = messages(evidence, language)
            if attempt:
                prompt[0]['content'] += ' The previous response was invalid. Return a short complete JSON object, no markdown, with all three required string fields.'
            prediction = llm.predict(prompt)
            if reference:
                prediction['caption_raw'] = prediction['caption']
                valid, missing = verify_caption(
                    prediction['caption'], report, language
                )

                print("[A11] Verification passed:", valid, flush=True)
                print("[A11] Missing evidence:", missing, flush=True)

                # A11: repair missing transcript without discarding Llama.
                if not valid and set(missing) == {"transcript"}:
                    transcript = report["transcription"].strip()

                    prefix = (
                        "Transcription : "
                        if language == "fr"
                        else "Transcript: "
                    )

                    candidate = (
                        prediction["caption"].rstrip()
                        + " "
                        + prefix
                        + chr(34)
                        + transcript
                        + chr(34)
                    )

                    repaired_valid, repaired_missing = verify_caption(
                        candidate, report, language
                    )

                    if repaired_valid:
                        prediction["caption"] = candidate
                        valid = True
                        missing = []

                        print(
                            "[A11] Transcript repaired successfully",
                            flush=True
                        )

                if not valid:
                    logger.info(
                        'A11: template fallback, missing=%d',
                        len(missing)
                    )
                    return hybrid_fallback(template)

                logger.info('A11: hybrid caption accepted')
            if not has_transcript and not reference:
                prediction.update(text_context='', semantic_context='', textual_tone='')
            return {**prediction, 'generation': 'generated_unverified'}
        except Exception as exc:
            # Do not log exception messages: schema errors can include private evidence.
            logger.warning('LLM attempt=%d error_type=%s', attempt + 1, type(exc).__name__)
            state = 'unavailable' if isinstance(exc, (RequestException, ModelNotAvailable)) else 'failed'
            if not isinstance(exc, (ValueError, jsonschema.ValidationError)):
                break
    if reference and template is not None:
        return hybrid_fallback(template, state)

    return {**fallback(evidence, language), 'llm_state': state}
