"""Create a factual report and executable notebook from the recorded analysis only."""
import argparse,json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main(split='test'):
    out=ROOT/'results'/('analysis' if split=='test' else 'analysis_'+split);status=json.loads((out/'status.json').read_text())
    rows=list(csv.DictReader((out/'summary.csv').open()))
    overall={(r['variant'],r['metric']):r for r in rows if r['category']=='overall'}
    def number(v,m):
        r=overall.get((v,m),{});s=r.get('mean','')
        return f'{float(s):.3f}' if s else 'NA'
    lines=['# Ablation of an enriched English audio-captioning system','',
        '**Experimental status:** '+str(status['completed'])+' / '+str(status['expected'])+' '+split+' outputs recorded; '+str(status['missing'])+' missing. This report must not be described as a completed study while any outputs are missing.','',
        '## Objective and design','',
        'The study examines the contribution of environmental, speaker, vocal-expression and transcript evidence to late-fusion captions. A0 combines Silero VAD, BEATs, WavLM, Wav2Vec2, Whisper-small and Llama 3.1 8B. Nine paired alternatives remove individual components, remove confidence filtering, replace the language model, replace generation with a factual template, or use a transcript-only baseline. No training is performed.','',
        '## Dataset and annotation methodology','',
        'Thirty independent test recordings comprise 8 speech-only, 6 sound-only, 10 speech/sound mixtures and 6 difficult mixtures. Five separate tuning recordings precede evaluation. LibriSpeech test-clean provides aligned human/book transcripts; ESC-10 provides human environmental labels. Speakers and original Freesound sources are not reused. FSD50K development source IDs are excluded. Full-clip RMS SNR is +10 dB for ordinary mixtures and -5 or 0 dB for difficult mixtures with two environmental components. Files are mono 16 kHz PCM16, 5–12 seconds. The manifest records source URLs, licenses, hashes and transformations. Constructed reference captions and perceptual audibility await human verification. Demographic attributes and emotional expression have no verified labels.','',
        '## Configuration and reproducibility','',
        'The supplied original integration script is retained byte-for-byte. Its prompt, few-shot examples, JSON parser, preprocessing, aggregation and caption rewriting are reused. BEATs uses full audio, CPU FP32 and the original 0.3 global threshold; Whisper uses the small checkpoint. Ollama uses temperature 0, a 4096-token context, JSON mode, no streaming and a 900-second timeout. Acoustic adapters use CPU, batch size one. Raw predictions are cached before filtering. The frozen configuration records dataset, implementation, checkpoint and Ollama model hashes. Test data are not used to select thresholds.','',
        '## Variants','',
        '| ID | Intervention |','|---|---|',
        '| A0 | Complete system |','| A1 | No BEATs evidence |','| A2 | No WavLM evidence |','| A3 | No Wav2Vec2 evidence |','| A4 | No Whisper evidence |','| A5 | No VAD; rerun full-recording speech branches |','| A6 | No score/confidence-margin filtering; original top-five cap retained |','| A8 | Qwen2.5 3B, identical A0 evidence and messages |','| A10 | Deterministic factual template |','| B1 | Standalone Whisper + Qwen, transcript only |','',
        '## Evaluation','',
        'All metric definitions and exact matching rules appear in METRICS.md and analyze.py. BLEU, METEOR and ROUGE-L against constructed references are lexical proxies. Coverage averages transcript content-word recall and known sound-label recall. Potential unsupported sound claims use restricted alias rules, not human faithfulness judgments. WER uses independent reference transcripts. Sound precision/F1 are restricted-ontology proxies because source annotations are not exhaustive. Unknown emotion, age and voice-label metrics, CIDEr and human ratings remain unavailable. Generation validity/success and fallback are operational measures, not caption-quality ratings.','',
        '## Quantitative observations','',
        '| Variant | Coverage proxy | Sound F1 proxy | WER | BLEU | METEOR | ROUGE-L | Flagged sound rate | LLM seconds |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    variants=['A0','A1','A2','A3','A4','A5','A6','A8','A10','B1']
    metrics=['coverage_proxy','environmental_f1_proxy','wer','bleu_constructed','meteor_constructed','rouge_l_constructed','unsupported_sound_indicator','uncached_generation_seconds']
    lines += ['| '+v+' | '+' | '.join(number(v,m) for m in metrics)+' |' for v in variants]
    lines += ['', 'Means use available observations only; consult summary.csv for n, median, standard deviation, missing counts and category results. A10 has no LLM latency or stochastic JSON-generation observation. Cached requests are excluded from the uncached latency mean.', '',
        '## Paired statistical analysis','',
        'Each variant is paired with A0 by recording ID. Mean differences and 95% percentile bootstrap intervals use 10,000 resamples, seed 42, and complete pairs only. Category groups are small (6–10 recordings); estimates are exploratory, with no multiple-comparison correction. The stored intervals must not be interpreted as proof of superiority, especially for constructed-reference proxies.','',
        '| Variant vs A0 | Coverage mean difference | 95% interval | Pairs |','|---|---:|---|---:|']
    pairs=list(csv.DictReader((out/'paired_bootstrap.csv').open()))
    for r in pairs:
        if r['category']=='overall' and r['metric']=='coverage_proxy':
            def f(k):return f"{float(r[k]):.3f}" if r[k] else 'NA'
            lines.append(f"| {r['variant']} | {f('mean_paired_difference')} | [{f('ci95_low')}, {f('ci95_high')}] | {r['n_pairs']} |")
    lines += ['', '## Architectural interpretation and LLM comparison','',
        'A1–A4 quantify changes in the recorded automatic proxies when the corresponding evidence is unavailable. Lower lexical coverage after removing a transcript is partly built into the metric and does not alone establish worse human captions. A5 also changes segment boundaries and thus acoustic predictions. A6 isolates threshold/margin filtering while retaining the ranking cap and uncertainty wording. A8 compares generators with identical multimodal messages; B1 changes both evidence and generator relative to A0. A10 tests the original factual template without LLM generation. See paired_bootstrap.csv for all available numerical contrasts; comparisons cannot establish verified speaker/emotion accuracy without independent labels.','',
        '## Qualitative examples requiring review','']
    observations=list(csv.DictReader((out/'per_recording.csv').open()))
    flagged=[r for r in observations if r.get('unsupported_sound_indicator')=='1.0']
    examples=(flagged or [r for r in observations if r.get('caption')])[:5]
    for r in examples:
        lines += [f"- {r['audio_id']} / {r['variant']}: {r['caption']}", '  Automatic sound flag: '+(r.get('unsupported_sound_labels') or 'none')+'. This is an inspection candidate, not a human-confirmed error.']
    lines += ['', '## Limitations and final assessment','',
        'This small controlled corpus does not represent real-world conversational diversity. Known source-ID separation reduces fine-tuning contamination but cannot rule out foundation-model pretraining overlap or undocumented training. Constructed references favor transcript copying and are not perceptual caption ground truth. Mixture audibility, emotion/identity estimates and apparent hallucinations require human review. The original caption rewriter can repeat an age-range suffix; this behavior is intentionally preserved rather than silently repaired in one condition. Variants execute in fixed blocks rather than randomized timing order. CPU latency includes possible loading, cache-state and thermal effects and retries; cached acoustic timings do not constitute independent end-to-end reruns. These timings are operational observations, not a controlled superiority benchmark. Blinded forms are provided but no human ratings are fabricated. The available results support an exploratory comparison of the documented proxies only; publication-quality claims about faithfulness, fluency or superiority require independent annotation and completed experiments.','',
        '## Sources','',
        '- LibriSpeech: https://www.openslr.org/12 (CC-BY 4.0).','- ESC-50 / ESC-10: https://github.com/karolpiczak/ESC-50 ; pinned revision and selected-source attribution in manifest.json and licenses/.','- FSD50K: https://zenodo.org/records/4060432 (development ID exclusion only).','',
        'Authors: Hajar LAZIZ and Jihane HAMOUCHI. Supervisor: Prof. Mohamed Amine CHADI. Master in Artificial Intelligence, Faculty of Sciences Semlalia, Cadi Ayyad University.']
    (ROOT/('REPORT.md' if split=='test' else 'REPORT_'+split+'.md')).write_text('\n'.join(lines)+'\n',encoding='utf-8')

    # IEEE-compatible text fragment; tables use table* for the two-column article.
    def tex_escape(text):
        return ''.join({'&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}','\\':r'\textbackslash{}'}.get(c,c) for c in text.replace('**',''))
    tex=['% Generated from the same recorded observations as REPORT.md. Requires graphicx.', r'\section{Ablation study}']
    in_table=False
    for line in lines[1:]:
        if line.startswith('|'):
            cells=[c.strip() for c in line.strip('|').split('|')]
            if all(set(c)<=set('-: ') for c in cells):continue
            if not in_table:
                tex += [r'\begin{table*}[t]\centering\scriptsize',r'\begin{tabular}{'+'l'*len(cells)+'}',r'\hline'];in_table=True
            tex.append(' & '.join(tex_escape(c) for c in cells)+r' \\')
            continue
        if in_table:tex += [r'\hline\end{tabular}\end{table*}'];in_table=False
        if line.startswith('## '):tex.append(r'\subsection{'+tex_escape(line[3:])+'}')
        elif line:tex.append(tex_escape(line)+r'\par')
    if in_table:tex += [r'\hline\end{tabular}\end{table*}']
    (out/'ieee_ablation.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')

    def md(s):return dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True))
    def code(s):return dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(keepends=True))
    cells=[md('# Reproducible paired ablation analysis\nActual recorded outputs only. See METRICS.md for proxy definitions and unavailable labels.'),
        code("from pathlib import Path\nimport sys, json\nroot = Path.cwd()\nif not (root / 'scripts/analyze.py').exists(): root = root / 'ablation_study'\nsys.path.insert(0, str(root / 'scripts'))\nfrom analyze import main, bootstrap\nmain('test')\nimport pandas as pd\nanalysis = root / 'results/analysis'\n"),
        code("status = json.loads((analysis / 'status.json').read_text())\nstatus"),
        md('## Overall and category statistics\nMeans, medians and sample standard deviations use available observations. Unknown metrics remain missing.'),
        code("summary = pd.read_csv(analysis / 'summary.csv')\nsummary[summary.category == 'overall']"),
        code("summary[summary.category != 'overall']"),
        md('## Paired bootstrap intervals\nRecording is the resampling unit. 10,000 repetitions, seed 42, complete pairs only.'),
        code("paired = pd.read_csv(analysis / 'paired_bootstrap.csv')\npaired[(paired.category == 'overall') & (paired.metric == 'coverage_proxy')]"),
        md('## Operational failures and qualitative inspection'),
        code("observations = pd.read_csv(analysis / 'per_recording.csv')\nobservations[observations.missing | (observations.fallback_rate == 1)]"),
        code("observations[observations.unsupported_sound_indicator == 1][['audio_id','variant','caption','unsupported_sound_labels']]"),
        code("from IPython.display import display, Image\ndisplay(Image(filename=str(analysis / 'paired_coverage.png')))"),
        md('## Interpretation\nRead REPORT.md. Blinded ratings are intentionally blank. No automatic metric here verifies demographic identity, emotional state, semantic faithfulness or human fluency.')]
    for i,cell in enumerate(cells):cell['id']=f'cell-{i:02}'
    nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.11')),nbformat=4,nbformat_minor=5)
    (ROOT/'statistical_analysis.ipynb').write_text(json.dumps(nb,indent=2),encoding='utf-8')
    print('Report and notebook generated from recorded observations')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',default='test',choices=['test','tuning','pilot']);main(p.parse_args().split)
