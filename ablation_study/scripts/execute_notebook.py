"""Execute the delivered notebook with an isolated, local kernelspec."""
import os,sys,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DEPS=ROOT/'cache/analysis_deps'
sys.path.insert(0,str(DEPS))
import nbformat
from nbclient import NotebookClient

def main(split):
    path=ROOT/'statistical_analysis.ipynb'
    notebook=nbformat.read(path,as_version=4)
    if split!='test':
        for cell in notebook.cells:
            if cell.cell_type=='code':cell.source=cell.source.replace("main('test')",f"main('{split}')").replace("root / 'results/analysis'",f"root / 'results/analysis_{split}'")
    for i,cell in enumerate(notebook.cells):cell['id']=f'cell-{i:02}'
    kernel_root=ROOT/'cache/jupyter';kernel=kernel_root/'kernels/ablation';kernel.mkdir(parents=True,exist_ok=True)
    (kernel/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Ablation study',language='python')))
    os.environ['JUPYTER_PATH']=str(kernel_root)
    os.environ['PYTHONPATH']=str(DEPS)+os.pathsep+os.environ.get('PYTHONPATH','')
    client=NotebookClient(notebook,timeout=180,kernel_name='ablation',resources={'metadata':{'path':str(ROOT)}})
    client.execute()
    target=path if split=='test' else ROOT/('statistical_analysis_'+split+'.ipynb')
    nbformat.write(notebook,target)
    print('Executed all notebook cells:',target.name)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',default='test',choices=['test','pilot','tuning']);main(p.parse_args().split)
