"""Explicit software mocks for Ollama transport and schema regression only."""
import json
import pytest
from src.models.qwen import Qwen
from src.fusion.caption_generator import generate
from src.fusion.prompts import messages


def test_ollama_configuration_and_canonical_json(monkeypatch):
    captured={}
    class Response:
        def raise_for_status(self): pass
        def json(self):return {'message':{'content':json.dumps({'caption':'A voice speaks.','text_context':'A test','textual_tone':'neutral'})},'done_reason':'stop'}
    def post(url, **kwargs):
        captured.update(url=url,**kwargs);return Response()
    monkeypatch.setattr('src.models.llm.requests.post',post)
    config={'backend':'ollama','url':'http://localhost:11434','model':'qwen2.5:3b','keep_alive':'30m','timeout':12,'max_tokens':256}
    result=Qwen(config).predict(messages({'whisper':[{'text':'A test'}]},'en'))
    assert result['text_context']=='A test'
    assert result['semantic_context']=='A test'
    assert captured['timeout']==(10,12)
    assert captured['json']['keep_alive']=='30m'
    assert captured['json']['format']=='json'
    assert captured['json']['options']['num_predict']==256
    assert 'semantic_context' not in captured['json']['messages'][0]['content']


def test_validation_retry_never_logs_private_output(caplog):
    class Invalid:
        config={'retries':1}
        calls=0
        def predict(self,messages):
            self.calls+=1
            raise ValueError('PRIVATE_TRANSCRIPT')
    q=Invalid();r=generate({'silero_vad':[{'start':0,'end':1}]},'en',q)
    assert q.calls==2 and r['generation']=='factual_fallback'
    assert 'error_type=ValueError' in caplog.text
    assert 'PRIVATE_TRANSCRIPT' not in caplog.text


def test_voice_not_duplicated_in_prompt_and_source_preserved():
    evidence={'silero_vad':[{'start':0,'end':1}], 'beats':[{'scores':{'Human_voice':.9,'Rain':.8}}]}
    compact=json.loads(messages(evidence,'en')[1]['content'])
    assert compact['beats'][0]['scores']=={'Rain':.8}
    assert 'Human_voice' in evidence['beats'][0]['scores']


def test_no_transcript_cannot_produce_textual_claims():
    class TestOnlyModel:
        config={'retries':0}
        def predict(self, messages):
            return {'caption':'Rain is audible.','text_context':'unsupported','semantic_context':'unsupported','textual_tone':'unsupported'}
    r=generate({'beats':[{'scores':{'Rain':.9}}]},'en',TestOnlyModel())
    assert r['text_context']==r['semantic_context']==r['textual_tone']==''


def test_conflicting_ages_not_sent_to_llm():
    evidence={'silero_vad':[{'start':0,'end':1}], 'wavlm':[
        {'start':0,'end':1,'age':{'thirties':.8},'gender':{'male':.9}},
        {'start':1,'end':2,'age':{'forties':.7},'gender':{'male':.9}}]}
    compact=json.loads(messages(evidence,'en')[1]['content'])
    assert compact['speech_detected'] is True
    assert all(not row['age'] and 'start' not in row for row in compact['wavlm'])
    assert evidence['wavlm'][0]['age']=={'thirties':.8}
