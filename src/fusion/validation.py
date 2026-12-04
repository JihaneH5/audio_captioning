import math
import jsonschema
CAPTION_SCHEMA = {'type':'object','required':['caption','text_context','textual_tone'],
 'additionalProperties':False,'properties':{k:{'type':'string','maxLength':4000} for k in ['caption','text_context','textual_tone']}}

def validate_caption(value):
    # Accept the historical API name only when the canonical field is absent.
    if isinstance(value, dict) and 'semantic_context' in value and 'text_context' not in value:
        value = dict(value)
        value['text_context'] = value.pop('semantic_context')
    jsonschema.validate(value, CAPTION_SCHEMA)
    if not value['caption'].strip(): raise ValueError('Empty caption')
    return {**value, 'semantic_context': value['text_context']}

def validate_rows(name, rows, segments):
    if not isinstance(rows, list) or len(rows) != len(segments): raise ValueError('Adapter must preserve segment count')
    for row, segment in zip(rows, segments):
        if not isinstance(row, dict): raise ValueError('Invalid adapter row')
        if row.get('start') != segment['start'] or row.get('end') != segment['end']:
            raise ValueError('Adapter timestamp/order mismatch')
        if row.get('status') == 'skipped': continue
        if name == 'whisper':
            if not isinstance(row.get('text'), str): raise ValueError('Invalid transcript')
        else:
            fields = ['age', 'gender'] if name == 'wavlm' else ['scores']
            for field in fields:
                scores = row.get(field)
                if not isinstance(scores, dict) or not scores: raise ValueError('Missing class scores')
                if name == 'beats' and len(scores) != 200: raise ValueError('BEATs requires 200 classes')
                if any(not isinstance(k,str) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1 for k,v in scores.items()):
                    raise ValueError('Invalid class confidence')
    return rows
