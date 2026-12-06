"""Deterministic licensed corpus: LibriSpeech test-clean + ESC-10; no model labels."""
import csv,hashlib,io,json,math,random,re,tarfile,zipfile
from pathlib import Path
import numpy as np
import requests,soundfile as sf
from scipy.signal import resample_poly
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'cache';CACHE.mkdir(exist_ok=True)
SEED=42

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def download(url,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return path
    with requests.get(url,stream=True,timeout=(20,90)) as r:
        r.raise_for_status()
        with path.with_suffix(path.suffix+'.part').open('wb') as f:
            for b in r.iter_content(1024*1024):f.write(b)
    path.with_suffix(path.suffix+'.part').replace(path);return path

def audio(path):
    x,s=sf.read(path,dtype='float32',always_2d=True);x=x.mean(1)
    if s!=16000:
        g=math.gcd(s,16000);x=resample_poly(x,16000//g,s//g)
    return x.astype('float32')

def main():
    rng=random.Random(SEED)
    revision='33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6' # pinned upstream Git revision
    base=f'https://raw.githubusercontent.com/karolpiczak/ESC-50/{revision}'
    meta=download(base+'/meta/esc50.csv',CACHE/'esc50.csv')
    license_path=download(base+'/LICENSE',ROOT/'licenses/ESC50_LICENSE.txt');license_text=license_path.read_text(encoding='utf-8')
    archive=download('https://www.openslr.org/resources/12/test-clean.tar.gz',CACHE/'test-clean.tar.gz')
    checks=download('https://www.openslr.org/resources/12/md5sum.txt',ROOT/'licenses/LibriSpeech_md5sum.txt').read_text()
    expected=next(line.split()[0] for line in checks.splitlines() if line.endswith('test-clean.tar.gz'))
    assert hashlib.md5(archive.read_bytes()).hexdigest()==expected
    print('Archives verified; selecting independent speakers',flush=True)
    speech=[]
    with tarfile.open(archive,'r:gz') as tar:
        members=tar.getmembers();texts={}
        for m in members:
            if m.name.endswith('.trans.txt'):
                for line in tar.extractfile(m).read().decode().splitlines():
                    key,text=line.split(' ',1);texts[key]=text
            if Path(m.name).name in ('LICENSE.TXT','SPEAKERS.TXT','README.TXT'):
                (ROOT/'licenses'/('LibriSpeech_'+Path(m.name).name)).write_bytes(tar.extractfile(m).read())
        candidates=[m for m in members if m.name.endswith('.flac')];rng.shuffle(candidates);speakers=set();existing={p.stem for p in CACHE.glob('*.flac')}
        for m in candidates:
            sid=Path(m.name).stem;speaker=sid.split('-')[0]
            if speaker in speakers:continue
            if len(existing)==28 and sid not in existing:continue
            cached=CACHE/(sid+'.flac');data=cached.read_bytes() if cached.exists() else tar.extractfile(m).read();info=sf.info(io.BytesIO(data))
            if not 5<=info.duration<=12:continue
            p=CACHE/(sid+'.flac');p.write_bytes(data);speakers.add(speaker)
            speech.append(dict(id=sid,speaker=speaker,path=p,transcript=texts[sid],dataset='LibriSpeech test-clean',license='CC-BY-4.0',source_url='https://www.openslr.org/12',archive_member=m.name,sha256=sha(p)))
            if len(speech)==28:break
    assert len(speech)==28
    categories=['dog','rain','sea_waves','clock_tick','helicopter','chainsaw','rooster','crackling_fire']
    fsd_zip=download('https://zenodo.org/records/4060432/files/FSD50K.ground_truth.zip?download=1',CACHE/'FSD50K.ground_truth.zip')
    with zipfile.ZipFile(fsd_zip) as z:
        dev=next(n for n in z.namelist() if n.endswith('/dev.csv'))
        excluded={r['fname'] for r in csv.DictReader(io.StringIO(z.read(dev).decode()))}
    rows=list(csv.DictReader(meta.open(encoding='utf-8')));env={'tuning':[],'test':[]};source_ids=set()
    for split,fold in [('tuning',4),('test',5)]:
        pools={}
        for cat in categories:
            candidates=[r for r in rows if r['category']==cat and r['esc10']=='True' and int(r['fold'])==fold];rng.shuffle(candidates);pools[cat]=candidates
        count=4 if split=='tuning' else 28
        for i in range(count):
            selected=False
            for offset in range(len(categories)):
                cat=categories[(i+offset)%len(categories)]
                while pools[cat]:
                    r=pools[cat].pop();source=r['filename'].split('-')[1]
                    attr=next((line for line in license_text.splitlines() if '['+'-'.join(r['filename'].split('-')[:3])+'.ogg]' in line),'')
                    if source not in excluded and source not in source_ids and attr and ('[CC0]' in attr or '[CC-BY]' in attr):
                        selected=True;break
                if selected:break
            if not selected:raise RuntimeError('Insufficient licensed unique sources')
            source_ids.add(source);url=base+'/audio/'+r['filename'];p=download(url,CACHE/r['filename'])
            env[split].append(dict(id=r['filename'],path=p,label=cat,dataset='ESC-10',license='CC-BY-3.0 subset; original '+('CC0' if '[CC0]' in attr else 'CC-BY'),attribution=attr,source_url=url,source_recording_id=source,revision=revision,sha256=sha(p)))
    plans=[('tuning','speech_only'),('tuning','sounds_only'),('tuning','speech_and_sounds'),('tuning','difficult_cases'),('tuning','speech_only')]
    plans += [('test',c) for c,n in [('speech_only',8),('sounds_only',6),('speech_and_sounds',10),('difficult_cases',6)] for _ in range(n)]
    manifest=[];annotations=[];si=0;ei={'tuning':0,'test':0}
    for index,(split,category) in enumerate(plans):
        aid=('U' if split=='tuning' else 'T')+str(index+1 if split=='tuning' else index-4).zfill(2)
        sp=None if category=='sounds_only' else speech[si]
        if sp:si+=1
        n=0 if category=='speech_only' else 2 if category=='difficult_cases' else 1
        sources=env[split][ei[split]:ei[split]+n];ei[split]+=n
        sx=audio(sp['path']) if sp else None;length=len(sx) if sp else 80000
        noises=[np.resize(audio(e['path']),length) for e in sources]
        snr=None;scale=1.;x=sx.copy() if sp else np.zeros(length,dtype='float32')
        if noises:
            noise=sum(z/(np.sqrt(np.mean(z*z))+1e-12) for z in noises)/len(noises)
            if sp:
                snr=(-5 if index%2 else 0) if category=='difficult_cases' else 10
                noise*=np.sqrt(np.mean(sx*sx))/(10**(snr/20)*np.sqrt(np.mean(noise*noise)))
            else:noise=audio(sources[0]['path'])
            x=x+noise
        peak=float(np.max(np.abs(x)));scale=min(1.,.95/max(peak,1e-12));x*=scale
        rel=Path('tuning' if split=='tuning' else 'test/'+category)/(aid+'.wav');dest=ROOT/rel;dest.parent.mkdir(parents=True,exist_ok=True);sf.write(dest,x,16000,subtype='PCM_16')
        components=[{k:str(v) if isinstance(v,Path) else v for k,v in e.items() if k!='path'} for e in ([sp] if sp else [])+sources]
        transcript=sp['transcript'] if sp else '';labels=[e['label'] for e in sources]
        caption=('An English voice reads: '+transcript+'. ' if sp else '')+('Sound annotations identify '+', '.join(labels).replace('_',' ')+'.' if labels else '')
        m=dict(audio_id=aid,split=split,category=category,file_path=rel.as_posix(),duration=len(x)/16000,sha256=sha(dest),components=components,snr_db=snr,common_peak_scale=scale,mixture_rule='full-clip RMS SNR; environmental components tiled/truncated; common peak scaling',training_overlap='ESC Freesound IDs excluded against all FSD50K dev train/val IDs; selected speakers/sources disjoint. Common Voice/CREMA-D fine-tuning corpora differ from LibriSpeech. Foundation-model pretraining and unreported team training overlap remain unknown')
        manifest.append(m);annotations.append(dict(audio_id=aid,file_path=rel.as_posix(),dataset_source=' + '.join(sorted({c['dataset'] for c in components})),audio_category=category,duration=m['duration'],speech_presence=bool(sp),environmental_sound_labels=json.dumps(labels),reference_transcription=transcript,vocal_expression='unknown',verified_age_group='unknown',verified_voice_label='unknown',semantic_topic='unknown',textual_tone='unknown',reference_caption=caption,annotation_source='LibriSpeech aligned human/book transcript; ESC-10 human class label; mixture construction log',verification_status='component annotations sourced; constructed caption and mixed audibility require human verification'))
    assert len({m['sha256'] for m in manifest})==35
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    with (ROOT/'annotations.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(annotations[0]));w.writeheader();w.writerows(annotations)
    (ROOT/'dataset_provenance.json').write_text(json.dumps(dict(seed=SEED,esc_revision=revision,archive_sha256=sha(archive),source_duplicates=0,speaker_reuse=0,fsd_dev_ids_excluded=len(excluded),fsd_ground_truth_sha256=sha(fsd_zip),ground_truth_policy='No AI predictions used as reference. Negative sound labels are not exhaustively annotated.'),indent=2),encoding='utf-8')
    print('Prepared 30 test + 5 tuning recordings',flush=True)
if __name__=='__main__':main()
