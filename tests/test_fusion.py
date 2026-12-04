import pytest
from src.fusion.evidence import filter_evidence
from src.fusion.validation import validate_caption, validate_rows
from src.fusion.caption_generator import fallback, generate

def test_filter_and_ambiguity():
    raw={'wavlm':[{'start':0,'end':1,'age':{'young':.55,'adult':.45},'gender':{'a':.8,'b':.2}}]}
    result=filter_evidence(raw,{'wavlm':{'threshold':.4}})['wavlm'][0]
    assert result['ambiguous']; assert result['gender']=={'a':.8}

def test_json_validation():
    with pytest.raises(Exception):validate_caption({'caption':'made up'})
    assert validate_caption({'caption':'Evidence','semantic_context':'','textual_tone':''})

@pytest.mark.parametrize('language',['fr','en'])
def test_fallback(language):
    result=fallback({'warnings':['missing']},language)
    assert result['generation']=='factual_fallback';assert result['semantic_context']==''

def test_malformed_retry():
    class TestLLM:
        config={'retries':1}
        calls=0
        def predict(self,messages):self.calls+=1;raise ValueError('Malformed output')
    model=TestLLM();result=generate({'silero_vad':[{'start':0,'end':1}]},'en',model)
    assert model.calls==2;assert result['generation']=='factual_fallback'

def test_bad_scores():
    with pytest.raises(ValueError):validate_rows('wav2vec2',[{'start':0,'end':1,'scores':{'sad':float('nan')}}],[{'start':0,'end':1}])


def test_complete_class_threshold_mapping():
    raw={'beats':[{'start':0,'end':1,'scores':{'rain':.8,'wind':.9}}]}
    with pytest.raises(ValueError):filter_evidence(raw,{'beats':{'threshold':.5,'thresholds':{'rain':.7}}})
    result=filter_evidence(raw,{'beats':{'threshold':.5,'thresholds':{'rain':.9,'wind':.8}}})
    assert result['beats'][0]['scores']=={'wind':.9}


def test_canonical_caption_schema_and_private_errors():
    assert validate_caption({'caption':'Evidence', 'text_context':'context', 'textual_tone':''})['semantic_context']=='context'
    with pytest.raises(Exception):
        validate_caption({'caption':'Evidence','text_context':3,'textual_tone':''})
    with pytest.raises(Exception):
        validate_caption({'caption':'Evidence','text_context':'','semantic_context':'conflict','textual_tone':''})


def test_empty_evidence_does_not_prompt_hallucination():
    class NeverCalled:
        def predict(self, messages): raise AssertionError('No evidence to describe')
    assert generate({'silero_vad':[]},'en',NeverCalled())['llm_state']=='skipped'
