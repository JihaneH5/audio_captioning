"""Explicit, revision-pinned downloads; never writes weights to Git."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    h = hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',choices=['beats','wavlm','wav2vec2','whisper'],default=['beats','wavlm','wav2vec2'])
    parser.add_argument('--beats-source',action='store_true')
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download,snapshot_download
    lock = json.loads((ROOT/'configs/models.lock.json').read_text())
    for name in args.models:
        entry = lock[name]
        destination = ROOT/'checkpoints'/name
        destination.mkdir(parents=True,exist_ok=True)
        if name=='whisper':
            snapshot_download(entry['repo_id'],revision=entry['revision'],local_dir=destination,
                allow_patterns=['*.json','*.txt','*.safetensors','*.tiktoken'])
            continue
        path = hf_hub_download(entry['repo_id'],entry['filename'],revision=entry['revision'],local_dir=destination)
        if 'backbone' in entry:
            backbone = entry['backbone']
            hf_hub_download(backbone['repo_id'],'config.json',revision=backbone['revision'],local_dir=destination)
        actual_hash = digest(path)
        if actual_hash != entry['sha256']:
            raise RuntimeError(name + ': checkpoint SHA-256 mismatch')
        manifest = {**entry,'sha256':actual_hash}
        (destination/'download-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(name+': downloaded and hashed '+entry['filename'])
    if args.beats_source:
        source = ROOT/'third_party/unilm'
        if not source.exists():
            subprocess.run(['git','clone','--filter=blob:none','--no-checkout','https://github.com/microsoft/unilm.git',str(source)],check=True)
            subprocess.run(['git','-C',str(source),'sparse-checkout','set','beats'],check=True)
        revision = lock['beats']['source_revision']
        subprocess.run(['git','-C',str(source),'checkout',revision],check=True)
        actual = subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
        if actual!=revision: raise RuntimeError('BEATs source revision mismatch')
        print('Pinned BEATs source installed; retain its upstream license.')

if __name__=='__main__': main()
