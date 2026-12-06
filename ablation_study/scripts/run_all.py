"""Sequential, resumable study execution; all child output is captured as stdout."""
import os,sys,subprocess,json,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parent

def step(*args):
    subprocess.run([sys.executable,*args],cwd=REPO,stderr=subprocess.STDOUT,check=True)

def main():
    os.chdir(REPO)
    if not (ROOT/'frozen_config.json').exists():
        step('-u','ablation_study/scripts/run_study.py','--pilot')
        step('ablation_study/scripts/validate_pilot.py')
        step('-u','ablation_study/scripts/run_study.py','--split','tuning','--freeze')
    for rel,digest in json.loads((ROOT/'evaluation_protocol.json').read_text())['sha256'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest,'Evaluation protocol changed: '+rel
    step('-u','ablation_study/scripts/run_study.py','--split','test')
    step('ablation_study/scripts/validate_results.py')
    step('ablation_study/scripts/analyze.py')
    step('ablation_study/scripts/report.py')
    step('ablation_study/scripts/execute_notebook.py')
    runtime=Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node'
    node=runtime/'bin/node.exe';scratch=ROOT/'cache/artifact';scratch.mkdir(parents=True,exist_ok=True)
    if node.exists():
        modules=scratch/'node_modules'
        if not modules.exists():
            quote=lambda value: "'"+str(value).replace("'","''")+"'"
            command='New-Item -ItemType Junction -Path '+quote(modules)+' -Target '+quote(runtime/'node_modules')+' | Out-Null'
            subprocess.run(['powershell','-NoProfile','-Command',command],check=True)
        shutil.copyfile(ROOT/'scripts/export_workbook.mjs',scratch/'export_workbook.mjs')
        subprocess.run([str(node),str(scratch/'export_workbook.mjs'),str(ROOT/'results/analysis')],stderr=subprocess.STDOUT,check=True)
    else:print('Artifact Tool unavailable: XLSX export requires the documented Codex runtime. Other outputs are saved.',flush=True)
    print('Study execution finished. Inspect completion counts, failures and human-verification requirements before publication.',flush=True)
if __name__=='__main__':main()
