"""Translate validated application evidence to the original caption report."""
from .reference_caption import build_messages, enforce_style


def report_from_evidence(evidence):
    report = dict(duration_seconds=evidence.get('duration_seconds',0),
        speech_intervals=evidence.get('silero_vad',[]),
        transcription=' '.join(r.get('text','') for r in evidence.get('whisper',[])),
        sound_models=['beats'],sound_training_smoke={'beats':False},
        sound_windows=[],gender_estimates=[],age_estimates=[],vocal_expressions=[])
    for row in evidence.get('beats',[]):
        events=[]
        for label,score in row.get('scores',{}).items():
            events.append(dict(label=label,ranking_score=score,beats_threshold=row.get('caption_thresholds',{}).get(label)))
        report['sound_windows'].append({'events':events})
    for row in evidence.get('wavlm',[]):
        for field,key,target in [('gender','gender_estimate','gender_estimates'),('age','age_group_estimate','age_estimates')]:
            scores=row.get('caption_distributions',{}).get(field,{})
            if not scores: continue
            best=max(scores,key=scores.get)
            report[target].append(dict(start=row['start'],end=row['end'],scores=scores,score=scores[best],**{key:best}))
    for row in evidence.get('wav2vec2',[]):
        scores=row.get('caption_distributions',{}).get('scores',{})
        if scores:
            best=max(scores,key=scores.get)
            report['vocal_expressions'].append(dict(start=row['start'],end=row['end'],vocal_expression_estimate=best,score=scores[best]))
    return report


def messages(evidence,language):
    return build_messages(report_from_evidence(evidence),{'output_language':language})


def style(caption,evidence):
    return enforce_style(caption,report_from_evidence(evidence))
