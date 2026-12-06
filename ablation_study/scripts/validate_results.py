"""Audit complete real result sets without assigning human quality labels."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import ROOT,VARIANTS,dump,hash_file

def main(split):
    records=[r for r in json.loads((ROOT/'manifest.json').read_text()) if r['split']==('tuning' if split=='pilot' else split)]
    if split=='pilot':records=records[:3]
    counts={'generated_unverified':0,'deterministic_template':0,'factual_template_llm_failed':0}
    cache_hits=0
    for audio in records:
        values={v:json.loads((ROOT/'results'/split/v/(audio['audio_id']+'.json')).read_text()) for v in VARIANTS}
        assert values['A0']['report']==values['A8']['report']
        assert values['A0']['digest']==values['A8']['digest']
        for v,r in values.items():
            assert r['audio_id']==audio['audio_id'] and r['variant']==v
            assert r['audio_sha256']==audio['sha256']==hash_file(ROOT/audio['file_path'])
            assert r['seconds']>=0
            assert all(isinstance(r[k],str) and r[k].strip() for k in ('caption','text_context','textual_tone'))
            assert r['generation'] in counts
            counts[r['generation']]+=1;cache_hits+=bool(r['request_cache_hit'])
            report=r['report']
            for field in {'A1':['sound_windows'],'A2':['age_estimates','gender_estimates'],'A3':['vocal_expressions'],'A4':['transcription','transcript_segments'],'A5':['speech_intervals'],'B1':['sound_windows','age_estimates','gender_estimates','vocal_expressions','speech_intervals']}.get(v,[]):
                assert not report[field],f'{v} retains removed evidence in {field}'
            if v=='B1':assert set(r['digest'])=={'transcript'}
            if v=='A6':assert all('beats_threshold' not in e for w in report['sound_windows'] for e in w['events'])
            if r['generation']=='factual_template_llm_failed':assert r['errors']
        assert values['A5']['report']['transcription']==values['B1']['report']['transcription']
    result=dict(split=split,expected=len(records)*len(VARIANTS),completed=sum(counts.values()),generation_counts=counts,request_cache_hits=cache_hits,checks_passed=True,human_quality_verified=False)
    dump(ROOT/'results'/('validation_'+split+'.json'),result);print(json.dumps(result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',default='test',choices=['test','tuning','pilot']);main(p.parse_args().split)
