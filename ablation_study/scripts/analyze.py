"""Reference-aware metrics and paired descriptive statistics; no human ratings fabricated."""
import argparse,csv,json,re,sys,random,math,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'cache/analysis_deps'))
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nltk.translate.bleu_score import sentence_bleu,SmoothingFunction
from nltk.translate.meteor_score import meteor_score
import nltk
nltk.data.path.insert(0,str(ROOT/'cache/nltk_data'))
VARIANTS=['A0','A1','A2','A3','A4','A5','A6','A8','A10','B1']
ALIASES={'crackling_fire':r'\bfire\b|\bcrackling\b','dog':r'\bdog\b|\bbark\w*\b','rain':r'\brain\b|\brainfall\b','sea_waves':r'\bwave\w*\b|\bsurf\b','clock_tick':r'\bclock\b|\btick\w*\b','helicopter':r'\bhelicopter\w*\b','chainsaw':r'\bchainsaw\w*\b','rooster':r'\brooster\w*\b|\bcock\s*crow\w*\b'}
STOP=set('a an the and or but is are was were be been to of in on at for with it this that i you he she they we his her their as by from not no'.split())
def tokens(s):return re.findall(r"[a-z]+(?:'[a-z]+)?",str(s).lower())
def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]
def rouge(a,b):
    if not a or not b:return 0.
    prev=[0]*(len(b)+1)
    for x in a:
        cur=[0]
        for j,y in enumerate(b,1):cur.append(prev[j-1]+1 if x==y else max(prev[j],cur[-1]))
        prev=cur
    l=prev[-1];return 2*l/(len(a)+len(b))
def detect(s):return {k for k,p in ALIASES.items() if re.search(p,str(s).lower().replace('_',' '))}
def bootstrap(delta):
    a=np.asarray(delta,dtype=float);a=a[np.isfinite(a)]
    if len(a)<2:return (np.nan,np.nan)
    rng=np.random.default_rng(42);m=a[rng.integers(0,len(a),(10000,len(a)))].mean(1)
    return tuple(np.percentile(m,[2.5,97.5]))

def main(split='test'):
    protocol=ROOT/'evaluation_protocol.json'
    if split=='test' and protocol.exists():
        for rel,digest in json.loads(protocol.read_text())['sha256'].items():
            assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,'Evaluation protocol changed: '+rel
    annotations={r['audio_id']:r for r in csv.DictReader((ROOT/'annotations.csv').open(encoding='utf-8'))}
    manifest=[r for r in json.loads((ROOT/'manifest.json').read_text()) if r['split']==('tuning' if split=='pilot' else split)]
    if split=='pilot':manifest=manifest[:3]
    output=ROOT/'results'/('analysis' if split=='test' else 'analysis_'+split);output.mkdir(parents=True,exist_ok=True);rows=[];blind=[];key=[]
    for variant in VARIANTS:
        for record in manifest:
            aid=record['audio_id'];p=ROOT/'results'/split/variant/(aid+'.json');a=annotations[aid]
            row=dict(audio_id=aid,variant=variant,category=record['category'],missing=not p.exists())
            if not p.exists():rows.append(row);continue
            r=json.loads(p.read_text());report=r['report'];caption=r['caption'];ref=tokens(a['reference_caption']);hyp=tokens(caption);trans=tokens(a['reference_transcription']);pred=tokens(report['transcription'])
            truth=set(json.loads(a['environmental_sound_labels']));pred_sounds=detect(' '.join(e['label'] for w in report['sound_windows'] for e in w['events']))
            tp=len(truth&pred_sounds);precision=tp/len(pred_sounds) if pred_sounds else 0.;recall=tp/len(truth) if truth else np.nan
            sound_f1=2*precision*recall/(precision+recall) if truth and precision+recall else 0. if truth else np.nan
            ct=set(trans)-STOP;wordcoverage=len(ct&set(hyp))/len(ct) if ct else np.nan
            claim_sounds=detect(caption);soundcoverage=len(claim_sounds&truth)/len(truth) if truth else np.nan
            unsupported=claim_sounds-truth-detect(a['reference_transcription'])
            coverage=[v for v in (wordcoverage,soundcoverage) if np.isfinite(v)]
            try:meteor=meteor_score([ref],hyp) if hyp else 0.
            except LookupError:meteor=np.nan
            syntax_valid=np.nan
            if variant!='A10':
                try:
                    json.loads(r['raw_responses'][-1]);syntax_valid=1.
                except (ValueError,IndexError):syntax_valid=0.
            observed_llm=r['seconds'] if not r['request_cache_hit'] and variant!='A10' else np.nan
            row.update(generation=r['generation'],fallback_rate=float(r['generation']=='factual_template_llm_failed'),generation_success=float(r['generation']=='generated_unverified') if variant!='A10' else np.nan,valid_json=syntax_valid,schema_valid_json=float(r['valid_json']) if r['valid_json'] is not None else np.nan,
                wer=distance(trans,pred)/len(trans) if trans and variant!='A4' else np.nan,
                environmental_precision_proxy=precision if truth else np.nan,environmental_recall=recall,environmental_f1_proxy=sound_f1,
                bleu_constructed=sentence_bleu([ref],hyp,smoothing_function=SmoothingFunction().method1) if hyp else 0.,meteor_constructed=meteor,rouge_l_constructed=rouge(ref,hyp),
                coverage_proxy=float(np.mean(coverage)) if coverage else np.nan,unsupported_sound_indicator=float(bool(unsupported)),unsupported_sound_labels=';'.join(sorted(unsupported)),
                uncached_generation_seconds=observed_llm,uncached_generation_rtf=observed_llm/record['duration'],request_cache_hit=r['request_cache_hit'],
                vocal_expression_accuracy=np.nan,vocal_expression_macro_f1=np.nan,age_accuracy=np.nan,voice_label_accuracy=np.nan,cider=np.nan,caption=caption)
            rows.append(row);blind.append(dict(audio_id=aid,audio_path=record['file_path'],caption=caption,coverage_rating='',faithfulness_rating='',fluency_rating='',notes=''));key.append((aid,variant))
    timings=[]
    for record in manifest:
        for mode in ('normal','no_vad'):
            evidence=ROOT/'results'/'evidence'/(record['audio_id']+'_'+mode+'.json')
            if evidence.exists():
                ev=json.loads(evidence.read_text())
                for model,seconds in ev['per_model_seconds'].items():
                    timings.append(dict(audio_id=record['audio_id'],category=record['category'],mode=mode,model=model,seconds=seconds,rtf=seconds/record['duration'],note='measured extraction; includes loading on first use; reused across variants'))
    pd.DataFrame(timings).to_csv(output/'acoustic_timings.csv',index=False)
    frame=pd.DataFrame(rows)
    required=['fallback_rate','generation_success','valid_json','schema_valid_json','wer','environmental_precision_proxy','environmental_recall','environmental_f1_proxy','bleu_constructed','meteor_constructed','rouge_l_constructed','coverage_proxy','unsupported_sound_indicator','uncached_generation_seconds','uncached_generation_rtf','vocal_expression_accuracy','vocal_expression_macro_f1','age_accuracy','voice_label_accuracy','cider']
    for c in required:
        if c not in frame:frame[c]=np.nan
    frame.to_csv(output/'per_recording.csv',index=False)
    metrics=[c for c in frame.columns if c not in ['audio_id','variant','category','missing','generation','unsupported_sound_labels','request_cache_hit','caption'] and pd.api.types.is_numeric_dtype(frame[c])]
    summaries=[];paired=[]
    for category in ['overall']+sorted({r['category'] for r in manifest}):
        sub=frame if category=='overall' else frame[frame.category==category]
        for variant in VARIANTS:
            part=sub[sub.variant==variant]
            for metric in metrics:
                values=part[metric].dropna();summaries.append(dict(category=category,variant=variant,metric=metric,n=len(values),missing_results=int(part.missing.sum()),mean=values.mean(),median=values.median(),std=values.std(ddof=1)))
                if variant!='A0':
                    base=sub[sub.variant=='A0'][['audio_id',metric]];match=part[['audio_id',metric]].merge(base,on='audio_id',suffixes=('_variant','_A0')).dropna();delta=match[metric+'_variant']-match[metric+'_A0'];lo,hi=bootstrap(delta)
                    paired.append(dict(category=category,variant=variant,metric=metric,n_pairs=len(delta),mean_paired_difference=delta.mean(),ci95_low=lo,ci95_high=hi))
    summary=pd.DataFrame(summaries);comparison=pd.DataFrame(paired);summary.to_csv(output/'summary.csv',index=False);comparison.to_csv(output/'paired_bootstrap.csv',index=False)
    summary[summary.category=='overall'].to_latex(output/'overall.tex',index=False,float_format='%.3f',longtable=True,na_rep='NA')
    overall=summary[summary.category=='overall']
    for metric,title in [('coverage_proxy','Lexical information coverage (proxy)'),('unsupported_sound_indicator','Potential unsupported sound claims (proxy)'),('bleu_constructed','BLEU against constructed references'),('uncached_generation_seconds','Uncached LLM generation latency (s)'),('generation_success','Generation success rate'),('environmental_f1_proxy','Environmental sound F1 (restricted proxy)'),('wer','Mean recording-level WER'),('meteor_constructed','METEOR against constructed references'),('rouge_l_constructed','ROUGE-L against constructed references'),('valid_json','Syntactic JSON validity'),('schema_valid_json','Strict schema-valid JSON rate'),('fallback_rate','LLM failure fallback rate')]:
        vals=overall[overall.metric==metric].set_index('variant').reindex(VARIANTS)
        if not vals['mean'].notna().any():continue
        fig,ax=plt.subplots(figsize=(7.2,3.5));ax.bar(VARIANTS,vals['mean'],color=['#245b63' if v=='A0' else '#91b9bd' for v in VARIANTS]);ax.set_ylabel(title);ax.set_title(f'{split.title()}: {len(manifest)} recordings',fontsize=10);ax.set_xticks(range(len(VARIANTS)),[f'{v}\n(n={int(vals.loc[v,"n"])})' for v in VARIANTS],fontsize=8);ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(output/(metric+'.png'),dpi=300);fig.savefig(output/(metric+'.pdf'));plt.close(fig)
    ci=comparison[(comparison.category=='overall')&(comparison.metric=='coverage_proxy')].set_index('variant').reindex(VARIANTS[1:]);fig,ax=plt.subplots(figsize=(7.2,3.5));y=ci.mean_paired_difference.to_numpy();lo=ci.ci95_low.to_numpy();hi=ci.ci95_high.to_numpy();ax.vlines(np.arange(len(y)),lo,hi,color='#245b63');ax.scatter(np.arange(len(y)),y,color='#245b63');ax.plot(np.arange(len(y)),lo,'_',color='#245b63');ax.plot(np.arange(len(y)),hi,'_',color='#245b63');ax.set_xticks(np.arange(len(y)),VARIANTS[1:]);ax.set_title(f'{split.title()}: paired recordings, available observations',fontsize=10);ax.axhline(0,color='gray',lw=1);ax.set_ylabel('Paired coverage-proxy difference vs A0\n95% bootstrap CI');fig.tight_layout();fig.savefig(output/'paired_coverage.png',dpi=300);fig.savefig(output/'paired_coverage.pdf');plt.close(fig)
    order=list(range(len(blind)));random.Random(42).shuffle(order);br=[];kr=[]
    for n,i in enumerate(order,1):
        blind_id=f'R{n:03}';br.append({'blind_id':blind_id,**blind[i]});kr.append(dict(blind_id=blind_id,audio_id=key[i][0],variant=key[i][1]))
    pd.DataFrame(br).to_csv(output/'human_evaluation_blind.csv',index=False);pd.DataFrame(kr).to_csv(output/'human_evaluation_key.csv',index=False)
    (output/'workbook_data.json').write_text(json.dumps({'summary':json.loads(overall.to_json(orient='records')),'paired':json.loads(comparison[comparison.category=='overall'].to_json(orient='records')),'observations':json.loads(frame.to_json(orient='records'))},indent=2),encoding='utf-8')
    status=dict(split=split,expected=len(manifest)*10,completed=int((~frame.missing).sum()),missing=int(frame.missing.sum()),caption_references='constructed; human verification pending',unavailable_metrics=['verified vocal-expression/age/voice-label metrics: no verified labels','CIDEr: no suitable independent human-written caption references','human coverage/faithfulness/fluency: ratings not collected'],bootstrap_repetitions=10000,seed=42)
    (output/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8');print(json.dumps(status),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',default='test',choices=['test','tuning','pilot']);main(p.parse_args().split)
