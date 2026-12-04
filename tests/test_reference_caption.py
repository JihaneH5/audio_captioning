"""Reference caption compatibility using explicitly synthetic software evidence."""
import json
from config import load_config
from src.fusion.evidence import filter_evidence
from src.fusion.reference_bridge import report_from_evidence,messages,style
from src.fusion.reference_caption import evidence_digest
from src.models.llama import Llama

def test_duration_weighted_age_distribution_and_reference_prompt():
    cfg=load_config()
    raw={'wavlm':[{'start':0,'end':3,'age':{'twenties':.8,'thirties':.2},'gender':{'male':.9,'female':.1}},
                   {'start':3,'end':4,'age':{'twenties':.2,'thirties':.8},'gender':{'male':.9,'female':.1}}]}
    e=filter_evidence(raw,cfg['models']);e.update(duration_seconds=4,silero_vad=[{'start':0,'end':4}],whisper=[{'text':'A software fixture.'}])
    digest=evidence_digest(report_from_evidence(e))
    assert digest['speaker_age_group']['label']=='twenties to thirties'
    assert digest['speaker_age_group']['mean_score']==.65
    prompt=messages(e,'en')
    assert len(prompt)==8 # system + three original examples + actual evidence
    assert json.loads(prompt[-1]['content'])==digest
    assert 'estimated age group' in style('A man speaks.',e)
    assert raw['wavlm'][0]['age']=={'twenties':.8,'thirties':.2}

def test_reference_ollama_options(monkeypatch):
    captured={}
    class Response:
        def raise_for_status(self): pass
        def json(self):return {'message':{'content':'{"caption":"Test.","text_context":"Test","textual_tone":"neutral"}'}}
    def post(url,**kwargs):captured.update(kwargs);return Response()
    monkeypatch.setattr('src.models.llm.requests.post',post)
    cfg=load_config()['llama'];Llama(cfg).predict(messages({},'en'))
    assert captured['json']['options']=={'temperature':0,'num_ctx':4096}
    assert captured['timeout']==(10,900)
    assert captured['json']['model']=='llama3.1:8b'


def test_age_range_style_does_not_duplicate_range():
    from src.fusion.reference_caption import enforce_style
    report={'gender_estimates':[], 'vocal_expressions':[], 'sound_windows':[],
            'age_estimates':[{'start':0,'end':1,'age_group_estimate':'thirties',
                             'scores':{'thirties':.5,'forties':.5}}]}
    fixed=enforce_style('A voice possibly in the thirties to forties speaks.',report)
    assert 'thirties to forties to forties' not in fixed
    assert fixed.count('thirties to forties')==1
    assert enforce_style(fixed,report)==fixed
