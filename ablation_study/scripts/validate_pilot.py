"""Audit the real pilot. Does not rate caption quality or alter model predictions."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import ROOT,VARIANTS,make_report,prompt,dump

def main():
    results={}
    for v in VARIANTS:
        for aid in ('U01','U02','U03'):
            r=json.loads((ROOT/'results/pilot'/v/(aid+'.json')).read_text())
            assert r['audio_id']==aid and r['variant']==v
            assert all(isinstance(r[k],str) and r[k].strip() for k in ('caption','text_context','textual_tone'))
            assert r['seconds']>=0 and r['errors'] is not None
            results[v,aid]=r
            rawdir=ROOT/'cache'/r['acoustic_cache_key']
            for mode in ('normal','no_vad'):
                ev=json.loads((rawdir/(aid+'_'+mode+'.json')).read_text())
                target=ROOT/'results/evidence'/(aid+'_'+mode+'.json')
                if not target.exists():dump(target,dict(audio_id=aid,config_hash=r['config_hash'],audio_sha256=r['audio_sha256'],**ev))
    for aid in ('U01','U02','U03'):
        assert results['A0',aid]['report']==results['A8',aid]['report']
        assert results['A0',aid]['digest']==results['A8',aid]['digest']
        assert not results['A1',aid]['report']['sound_windows']
        assert not results['A2',aid]['report']['age_estimates']
        assert not results['A2',aid]['report']['gender_estimates']
        assert not results['A3',aid]['report']['vocal_expressions']
        assert not results['A4',aid]['report']['transcription']
        assert not results['A5',aid]['report']['speech_intervals']
        assert set(results['B1',aid]['digest'])=={'transcript'}
        assert results['A5',aid]['report']['transcription']==results['B1',aid]['report']['transcription']
    failures=[dict(audio_id=r['audio_id'],variant=r['variant'],errors=r['errors']) for r in results.values() if r['generation']=='factual_template_llm_failed']
    value=dict(completed=len(results),checks_passed=True,review_kind='automated engineering checks plus inspection of recorded captions; not human annotation',failures=failures,decision='Retain original configuration. A recorded model/schema failure is an outcome, not an implementation error. No selective regeneration.',quality_limitations=['Whisper without VAD transcribed dog barks as Wop on U02','Qwen B1 U02 returned empty context twice; original parser correctly rejected it','Original age rewriter can duplicate range suffix; preserved for every condition'],human_verification='pending')
    dump(ROOT/'pilot_validation.json',value);print(json.dumps(value),flush=True)
if __name__=='__main__':main()
