const $ = id => document.getElementById(id);
const names = {silero_vad:'Silero VAD',beats:'BEATs',wavlm:'WavLM',wav2vec2:'Wav2Vec2',whisper:'Whisper',qwen:'Qwen2.5',fusion:'Multimodal Fusion'};
let file, job, result, busy=false;
function stages(values={}) {
 $('stages').replaceChildren(...Object.entries(names).map(([key,name],index)=>{
  const li=document.createElement('li');
  for(const [text,cls] of [[String(index+1).padStart(2,'0'),'stage-index'],[name,'stage-name'],[values[key]||'pending','stage-state state-'+(values[key]||'pending')]]){
   const span=document.createElement('span');span.textContent=text;span.className=cls;li.append(span);
  }return li;
 }));
}
async function api(url,options={}) {
 const response=await fetch(url,options); const data=response.status===204?null:await response.json();
 if(!response.ok) throw new Error(data?.error?.message||'Request failed');return data;
}
function notice(text){$('notice').textContent=text;}
function selectFile(selected){if(busy)return;file=selected;if(!file)return;$('filename').textContent=file.name;$('analyze').disabled=false;previewAudio(file);}
$('audio-file').onchange=e=>selectFile(e.target.files[0]);
for(const type of ['dragover','drop']) $('dropzone').addEventListener(type,e=>{e.preventDefault();if(type==='drop')selectFile(e.dataTransfer.files[0]);});
function setBusy(value){busy=value;$('analyze').disabled=value||!file;$('regenerate').disabled=value;$('audio-file').disabled=value;}
async function poll(){
 try {
  const state=await api('/api/jobs/'+job);stages(state.stages);$('job-state').textContent=state.state.toUpperCase();
  if(state.state==='completed'){result=await api('/api/results/'+job);show();setBusy(false);return;}
  if(state.state==='failed')throw new Error(state.error||'Analysis failed');
  setTimeout(poll,700);
 }catch(e){notice(e.message);setBusy(false);}
}
$('analyze').onclick=async()=>{
 setBusy(true);notice('');$('results').hidden=true;
 try{
  if(job){await api('/api/jobs/'+job,{method:'DELETE'});job=null;}
  const data=new FormData();data.append('audio',file);data.append('input_language',$('input-language').value);data.append('output_language',$('output-language').value);
  const response=await api('/api/analyze',{method:'POST',body:data});job=response.id;poll();
 }catch(e){notice(e.message);setBusy(false);}
};
function show(){
 $('results').hidden=false;$('caption').textContent=result.caption;$('generation').textContent=result.generation.replaceAll('_',' ');
 const e=result.evidence,p=result.performance;
 $('warnings').textContent=(e.warnings||[]).join('\n');$('evidence').textContent=JSON.stringify(e,null,2);
 $('transcript').textContent=(e.whisper||[]).map(x=>x.text||'').join(' ')||'No transcription available.';
 $('context').textContent=result.semantic_context||'No supported semantic context.';$('tone').textContent=result.textual_tone||'No supported textual tone.';
 $('voice').textContent=JSON.stringify({speaker_estimates:e.wavlm||[],vocal_emotion_estimates:e.wav2vec2||[]},null,2);
 $('metrics').replaceChildren(...[[p.total_seconds.toFixed(2)+' s','Total inference'],[p.real_time_factor.toFixed(3),'Real-Time Factor'],[p.cache_hit?'Hit':'Miss','Evidence cache'],[Object.values(p.models).map(x=>x.device).filter(Boolean).filter((v,i,a)=>a.indexOf(v)===i).join(' / ')||'Unavailable','Configured execution']].map(([value,label])=>{const d=document.createElement('div');d.className='metric';const a=document.createElement('strong'),b=document.createElement('span');a.textContent=value;b.textContent=label;d.append(a,b);return d;}));
 const sounds={};for(const row of e.beats||[])for(const [label,score] of Object.entries(row.scores||{}))sounds[label]=Math.max(sounds[label]||0,score);
 renderChart('sounds-chart',Object.keys(sounds),Object.values(sounds),'Score','#a2c9bd');$('sound-list').textContent=Object.entries(sounds).map(([k,v])=>k+': '+v.toFixed(3)).join(' Â· ')||'No accepted environmental predictions.';
 renderChart('times-chart',Object.keys(p.per_model_seconds).map(k=>names[k]||k),Object.values(p.per_model_seconds),'Seconds','#a6bde0');$('times-list').textContent=Object.entries(p.per_model_seconds).map(([k,v])=>names[k]+': '+v.toFixed(2)+' s').join(' Â· ');
 $('timeline').replaceChildren();
 const intervals=[...(e.silero_vad||[]).map(x=>({...x,speech:true})),...(e.non_speech_intervals||[])].sort((a,b)=>a.start-b.start);
 for(const x of intervals){const d=document.createElement('div');d.className=x.speech?'speech':'nonspeech';d.style.width=((x.end-x.start)/e.duration_seconds*100)+'%';d.title=(x.speech?'Speech':'Non-speech')+' '+x.start.toFixed(2)+'â€“'+x.end.toFixed(2)+' s';$('timeline').append(d);}
 $('timeline-label').textContent=e.silero_vad===undefined?'VAD unavailable; timeline unknown.':'Purple: speech Â· Green: non-speech. '+intervals.map(x=>(x.speech?'Speech ':'Non-speech ')+x.start.toFixed(1)+'â€“'+x.end.toFixed(1)+' s').join('; ');
 loadModels();
}
$('regenerate').onclick=async()=>{setBusy(true);try{await api('/api/caption/'+job,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({output_language:$('output-language').value})});poll();}catch(e){notice(e.message);setBusy(false);}};
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText(result.caption);notice('Caption copied.');}catch{notice('Clipboard unavailable; select and copy the caption.');}};
$('download').onclick=()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='audio-analysis.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
$('delete').onclick=async()=>{try{await api('/api/jobs/'+job,{method:'DELETE'});job=null;result=null;$('results').hidden=true;stages();notice('Audio and results deleted.');}catch(e){notice(e.message);}};
async function loadModels(){try{const models=await api('/api/models');$('models').replaceChildren(...Object.entries(models).map(([name,state])=>{const p=document.createElement('p');p.textContent=(names[name]||name)+': '+state.status;return p;}));}catch(e){notice(e.message);}}
stages();loadModels();
