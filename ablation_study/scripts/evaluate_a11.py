"""Exploratory A11 evaluation on frozen A0 reports; no acoustic inference.
Run from repository root: python ablation_study/scripts/evaluate_a11.py
Optional: --external path/to/external_captions.csv; --score-only; --limit 1
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
OUT = ROOT / 'results' / 'a11_evaluation'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def evidence_from_report(report):
    # Reverse the production bridge without re-running acoustic models.
    e = dict(duration_seconds=report['duration_seconds'],
             silero_vad=report['speech_intervals'],
             whisper=report['transcript_segments'], beats=[], wavlm=[], wav2vec2=[])
    for w in report['sound_windows']:
        events = w['events']
        e['beats'].append(dict(start=w.get('start', 0), end=w.get('end', report['duration_seconds']),
            scores={x['label']: x['ranking_score'] for x in events},
            caption_thresholds={x['label']: x.get('beats_threshold') for x in events}))
    # Keep the order within each branch: one bridge row per original estimate.
    for field, rows in [('gender', report['gender_estimates']), ('age', report['age_estimates'])]:
        for r in rows:
            e['wavlm'].append(dict(start=r['start'], end=r['end'], caption_distributions={field:r['scores']}))
    for r in report['vocal_expressions']:
        e['wav2vec2'].append(dict(start=r['start'], end=r['end'], caption_distributions={'scores':r['scores']}))
    return e


def generate_all(manifest, limit):
    import requests
    from config import load_config
    from src.models.llama import Llama
    from src.fusion.caption_generator import generate
    from src.fusion.reference_bridge import report_from_evidence
    from src.fusion.reference_caption import factual_caption, evidence_digest
    from src.fusion.hybrid_caption import verify_caption
    frozen = read(ROOT / 'frozen_config.json')
    cfg = frozen['configuration']
    expected_key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    assert digest(ROOT / 'manifest.json') == cfg['manifest_sha256'], 'Manifest changed'
    assert digest(ROOT / 'scripts/core.py') == cfg['implementation_sha256'], 'Original core changed'
    assert digest(ROOT / 'vendor/audio_captioning_final.py') == cfg['source_sha256'], 'Original vendor changed'
    protocol = ROOT / 'evaluation_protocol.json'
    if protocol.exists():
        for rel, expected in read(protocol)['sha256'].items():
            assert digest(ROOT / rel) == expected, 'Original evaluation protocol changed: ' + rel
    tags = requests.get(cfg['ollama_url'] + '/api/tags', timeout=10).json()['models']
    models = {x['name']:x['digest'] for x in tags}
    name = cfg['llama_model']
    assert models.get(name) == frozen['ollama_digests'][name], 'Llama digest changed'
    llm_config = load_config()['llama']
    assert llm_config.get('prompt_profile') == 'integration_script', 'Wrong production prompt profile'
    # Instantiate the very same production adapter and call the production generation function.
    model = Llama(llm_config)
    provenance = dict(model=name, model_digest=models[name], frozen_config_hash=expected_key,
        implementation={str(p.relative_to(REPO)):digest(p) for p in [Path(__file__), REPO/'config.py', *sorted((REPO/'src/fusion').glob('*.py')), REPO/'src/models/llm.py', REPO/'src/models/llama.py']},
        source_reports={m['audio_id']:digest(ROOT/'results/test/A0'/(m['audio_id']+'.json')) for m in manifest},
        # Store a hash, not config values which may contain secrets.
        llm_config_hash=hashlib.sha256(json.dumps(llm_config, sort_keys=True, default=str).encode()).hexdigest())
    meta = OUT/'provenance.json'
    if meta.exists():
        assert read(meta) == provenance, 'A11 configuration changed; archive a11_evaluation before restarting'
    else:
        save(meta, provenance)
    todo = manifest[:limit] if limit else manifest
    for i, m in enumerate(todo, 1):
        aid = m['audio_id']
        dest = OUT/'captions'/(aid+'.json')
        if dest.exists():
            print('SKIP', aid, flush=True)
            continue
        base = read(ROOT/'results/test/A0'/(aid+'.json'))
        a10 = read(ROOT/'results/test/A10'/(aid+'.json'))
        assert base['config_hash'] == a10['config_hash'] == expected_key
        assert base['audio_sha256'] == a10['audio_sha256'] == m['sha256']
        report = base['report']
        evidence = evidence_from_report(report)
        bridged = report_from_evidence(evidence)
        assert evidence_digest(bridged) == evidence_digest(report), 'Evidence digest mismatch: '+aid
        assert factual_caption(bridged,'en') == a10['caption'], 'A10 template mismatch: '+aid
        print(f'[{i}/{len(todo)}] GENERATE A11 {aid}', flush=True)
        start = time.perf_counter()
        result = generate(evidence,'en',model)
        seconds = time.perf_counter()-start
        valid, missing = verify_caption(result['caption'],bridged,'en')
        if result['generation'] == 'generated_unverified':
            raw = result.get('caption_raw', result['caption'])
            state = 'transcript_repair' if raw != result['caption'] else 'accepted'
            assert valid, 'Generated caption failed coverage verification: '+aid
        else:
            state = 'fallback'
        save(dest, dict(audio_id=aid, category=m['category'], audio_sha256=m['sha256'],
             state=state, seconds=seconds, coverage_check=valid, missing=missing, **result))
        print('SAVED',aid,state,round(seconds,2),'s',flush=True)


def score(manifest, external):
    import numpy as np
    # Exact token, sound-alias and bootstrap functions from the original study.
    from analyze import tokens, detect, STOP, bootstrap
    ann = {a['audio_id']:a for a in csv.DictReader((ROOT/'annotations.csv').open(encoding='utf-8'))}
    systems = {}
    for v in ['A0','A10','B1']:
        systems[v] = {m['audio_id']:read(ROOT/'results/test'/v/(m['audio_id']+'.json'))['caption'] for m in manifest}
    actual = {m['audio_id']:read(OUT/'captions'/(m['audio_id']+'.json')) for m in manifest if (OUT/'captions'/(m['audio_id']+'.json')).exists()}
    systems['A11'] = {aid:r['caption'] for aid,r in actual.items()}
    if external:
        with Path(external).open(encoding='utf-8-sig',newline='') as f:
            ext = list(csv.DictReader(f))
        ids = [r['audio_id'] for r in ext]
        assert len(ids)==len(set(ids)) and set(ids)=={m['audio_id'] for m in manifest}, 'External CSV must contain exactly the same test IDs'
        systems['Qwen2-Audio-7B'] = {r['audio_id']:r['caption'] for r in ext}
    def metrics(cap,a):
        truth=set(json.loads(a['environmental_sound_labels']))
        content=set(tokens(a['reference_transcription']))-STOP
        return (len(content & set(tokens(cap)))/len(content) if content else np.nan,
                len(detect(cap)&truth)/len(truth) if truth else np.nan)
    rows=[]; table={}; summary=[]; paired=[]
    for v,caps in systems.items():
        vals=[]
        for m in manifest:
            aid=m['audio_id']; w,s=metrics(caps[aid],ann[aid]) if aid in caps else (np.nan,np.nan)
            vals.append((w,s))
            rows.append(dict(system=v,audio_id=aid,category=m['category'],word_coverage=w,sound_recall=s,available=aid in caps))
        table[v]=np.asarray(vals,dtype=float)
        a=table[v]; counts=np.isfinite(a).sum(axis=0)
        means=[float(np.nanmean(a[:,j])) if counts[j] else None for j in range(2)]
        summary.append(dict(system=v,completed=len(caps),word_coverage=means[0],n_words=int(counts[0]),sound_recall=means[1],n_sounds=int(counts[1])))
    for v in table:
        if v=='A0': continue
        for j,k in enumerate(['word_coverage','sound_recall']):
            delta=table[v][:,j]-table['A0'][:,j]; d=delta[np.isfinite(delta)]
            lo,hi=bootstrap(d)
            paired.append(dict(system=v,metric=k,n_pairs=len(d),mean_difference=float(d.mean()) if len(d) else None,ci95_low=lo,ci95_high=hi))
    OUT.mkdir(parents=True,exist_ok=True)
    for name,data in [('summary',summary),('per_recording',rows),('paired_bootstrap',paired)]:
        if data:
            with (OUT/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    states=Counter(r['state'] for r in actual.values())
    status=dict(expected=len(manifest),completed=len(actual),missing=len(manifest)-len(actual),states=dict(states),mean_generation_seconds=float(np.mean([r['seconds'] for r in actual.values()])) if actual else None,external_included=bool(external),interpretation='Exploratory post-hoc comparison; lexical proxies, not semantic accuracy')
    save(OUT/'status.json',status)
    print('\nSYSTEM                      WORD COVERAGE (n)   SOUND RECALL (n)')
    def fmt(x):return 'NA' if x is None else f'{x:.3f}'
    for r in summary:
        print(f"{r['system']:25s} {fmt(r['word_coverage']):>8s} ({r['n_words']:2d}) {fmt(r['sound_recall']):>12s} ({r['n_sounds']:2d})")
    print(json.dumps(status,indent=2),flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for key,label in [('word_coverage','Word coverage'),('sound_recall','Sound recall')]:
        fig,ax=plt.subplots(figsize=(7,4)); available=[r for r in summary if r[key] is not None]
        bars=ax.bar([r['system'] for r in available],[100*r[key] for r in available]);ax.bar_label(bars,fmt='%.1f%%');ax.set_ylim(0,110);ax.set_ylabel(label+' (%)');ax.set_title(f'Exploratory comparison — A11 {len(actual)}/{len(manifest)} clips');ax.tick_params(axis='x',rotation=15);fig.tight_layout();fig.savefig(OUT/(key+'.png'),dpi=300);fig.savefig(OUT/(key+'.pdf'));plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int);p.add_argument('--score-only',action='store_true');p.add_argument('--external');a=p.parse_args()
    manifest=[m for m in read(ROOT/'manifest.json') if m['split']=='test']
    assert len(manifest)==30 and len({m['audio_id'] for m in manifest})==30
    if not a.score_only:generate_all(manifest,a.limit)
    score(manifest,a.external)
