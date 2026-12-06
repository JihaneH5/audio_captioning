"""Synthetic test fixtures only: no test prediction is an experimental observation."""
import sys,copy,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from core import make_report,prompt,original,fallback

def fixtures():
    raw={'silero_vad':[{'start':0,'end':1}],
         'beats':[{'start':0,'end':1,'scores':{'LEAK_SOUND':.9,'Rain':.1}}],
         'wavlm':[{'start':0,'end':1,'age':{'LEAK_AGE':1.},'gender':{'LEAK_GENDER':1.}}],
         'wav2vec2':[{'start':0,'end':1,'scores':{'LEAK_EMOTION':1.}}],
         'whisper':[{'start':0,'end':1,'text':'LEAK_TRANSCRIPT'}]}
    return {'raw':raw,'duration_seconds':1}, {'raw':{'wavlm':[],'wav2vec2':[],'whisper':[{'start':0,'end':1,'text':'FULL_RECORDING_TRANSCRIPT'}]}}

def test_removal_before_prompt_and_style():
    cached,nv=fixtures();cfg={'beats_threshold':.3}
    for variant,strings in [('A1',['LEAK_SOUND']),('A2',['LEAK_AGE','LEAK_GENDER']),('A3',['LEAK_EMOTION']),('A4',['LEAK_TRANSCRIPT'])]:
        report=make_report(cached,variant,cfg,nv);messages,_=prompt(report,variant)
        joined=json.dumps([report,messages,original.enforce_style('A voice speaks.',report),fallback(report,variant)])
        assert all(s not in joined for s in strings)
    assert 'LEAK_SOUND' in json.dumps(cached)

def test_no_vad_and_baseline_use_full_recording_transcript():
    cached,nv=fixtures()
    for variant in ['A5','B1']:
        r=make_report(cached,variant,{'beats_threshold':.3},nv);m,d=prompt(r,variant)
        assert r['transcription']=='FULL_RECORDING_TRANSCRIPT'
        assert not r['speech_intervals']
        assert 'LEAK_TRANSCRIPT' not in json.dumps(m)
        if variant=='B1':assert set(d)=={'transcript'}
        else:assert d['speech_detected'].startswith('not available')

def test_unfiltered_raw_and_identical_llm_evidence():
    c,n=fixtures();cfg={'beats_threshold':.3}
    a0=make_report(c,'A0',cfg,n);a8=make_report(c,'A8',cfg,n)
    assert a0==a8 and prompt(a0,'A0')==prompt(a8,'A8')
    a6=make_report(c,'A6',cfg,n)
    assert any(e['label']=='Rain' for e in a6['sound_windows'][0]['events'])
    assert not any(e['label']=='Rain' for e in a0['sound_windows'][0]['events'])
    assert all('beats_threshold' not in e for e in a6['sound_windows'][0]['events'])
