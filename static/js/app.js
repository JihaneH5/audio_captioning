/* All analysis evidence and processing states come from the Flask API. */
'use strict';
const $=id=>document.getElementById(id);
const settings=JSON.parse($('app-settings').textContent);
const names={silero_vad:'Silero VAD',beats:'BEATs',wavlm:'WavLM',wav2vec2:'Wav2Vec2',whisper:'Whisper',llama:'Llama 3.1 8B',fusion:'Multimodal fusion'};
let file=null,job=null,result=null,busy=false,recordingState='idle',pollTimer=null,pollToken=0;
function notice(text){$('notice').textContent=text;}
function stages(values={}){
  $('stages').replaceChildren(...Object.entries(names).map(([key,name],i)=>{
    const li=document.createElement('li');
    for(const [text,cls] of [[String(i+1).padStart(2,'0'),'stage-index'],[name,'stage-name'],[values[key]||'pending','stage-state state-'+(values[key]||'pending')]]){
      const span=document.createElement('span');span.textContent=text;span.className=cls;li.append(span);
    }return li;
  }));
}
function syncControls(){
  const locked=busy||recordingState!=='idle';
  $('analyze').disabled=locked||!file;$('audio-file').disabled=locked;$('clear').disabled=locked||!file;
  $('regenerate').disabled=locked||!result;$('delete').disabled=locked||!job;
  $('record').disabled=busy||['requesting','encoding'].includes(recordingState);
}
async function api(url,options={}){
  const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),30000);
  try{
    const response=await fetch(url,{...options,signal:controller.signal});
    const data=response.status===204?null:await response.json();
    if(!response.ok)throw new Error(data?.error?.message||'Request failed');return data;
  }catch(e){if(e.name==='AbortError')throw new Error('The server did not respond in time. Check that python app.py is running.');throw e;}
  finally{clearTimeout(timer);}
}
function clearResults(){result=null;$('results').hidden=true;stages();$('job-state').textContent='READY TO START';}
function selectFile(selected){
  if(busy||recordingState!=='idle'||!selected)return;
  if(!/\.(wav|flac)$/i.test(selected.name)){notice('Choose a WAV or FLAC file. MP3, M4A and OGG are not enabled on the server.');return;}
  if(!selected.size||selected.size>settings.maxUploadMB*1024*1024){notice('Choose a non-empty file smaller than '+settings.maxUploadMB+' MB.');return;}
  file=selected;notice('');clearResults();$('filename').textContent=file.name;syncControls();
  previewAudio(file,seconds=>{
    if(file!==selected)return;
    if(Number.isFinite(seconds)&&(seconds<=0||seconds>settings.maxDuration)){
      file=null;clearAudioPreview();syncControls();notice('Audio must be non-empty and no longer than '+settings.maxDuration+' seconds.');
    }
  },message=>{if(file===selected)notice(message);});
}
$('audio-file').onchange=e=>selectFile(e.target.files[0]);
for(const type of ['dragover','dragleave','drop'])$('dropzone').addEventListener(type,e=>{
  e.preventDefault();$('dropzone').classList.toggle('dragging',type==='dragover'&&!busy&&recordingState==='idle');
  if(type==='drop')selectFile(e.dataTransfer.files[0]);
});
const recorder=new AudioRecorder({maxDuration:settings.maxDuration,onFile:selectFile,onError:notice,onState:(state,seconds)=>{
  recordingState=state;$('record').classList.toggle('recording',state==='recording');
  $('record-label').textContent=state==='recording'?'Stop recording':state==='requesting'?'Allow microphone access':state==='encoding'?'Preparing WAV…':'Record audio';
  $('record-status').textContent=state==='recording'?'Recording '+seconds.toFixed(1)+' / '+settings.maxDuration+' seconds':state==='encoding'?'Converting your recording to WAV…':'';
  syncControls();
}});
$('record').onclick=()=>{notice('');if(recordingState==='recording')recorder.stop();else recorder.start();};
async function removeJob(){if(job){await api('/api/jobs/'+job,{method:'DELETE'});job=null;}}
$('clear').onclick=async()=>{
  busy=true;syncControls();
  try{await removeJob();file=null;$('audio-file').value='';clearAudioPreview();clearResults();notice('Audio and server session cleared.');}
  catch(e){notice(e.message);}finally{busy=false;syncControls();}
};
async function poll(token){
  try{
    const state=await api('/api/jobs/'+job);if(token!==pollToken)return;
    stages(state.stages);$('job-state').textContent=state.state.toUpperCase();
    if(state.state==='completed'){
      result=await api('/api/results/'+job);if(token!==pollToken)return;
      show();busy=false;syncControls();return;
    }
    if(state.state==='failed')throw new Error(state.error||'Analysis failed');
    pollTimer=setTimeout(()=>poll(token),700);
  }catch(e){if(token!==pollToken)return;notice(e.message);busy=false;syncControls();}
}
$('analyze').onclick=async()=>{
  if(!file||busy)return;busy=true;syncControls();notice('');clearResults();
  try{
    await removeJob();const data=new FormData();data.append('audio',file);
    data.append('input_language','auto');data.append('output_language','en');
    const response=await api('/api/analyze',{method:'POST',body:data});job=response.id;poll(++pollToken);
  }catch(e){notice(e.message);busy=false;syncControls();}
};
function estimates(id,rows,fields){
  const target=$(id);target.replaceChildren();
  if(!rows?.length){target.textContent='No estimate available.';return;}
  for(const row of rows){
    const entry=document.createElement('div');entry.className='estimate';const time=document.createElement('time');time.textContent=row.start.toFixed(2)+'–'+row.end.toFixed(2)+' s';entry.append(time);
    if(row.status==='skipped'){const p=document.createElement('p');p.textContent='Skipped: '+(row.reason||'insufficient audio');entry.append(p);}
    else for(const [key,label] of fields){const p=document.createElement('p');const values=Object.entries(row[key]||{}).sort((a,b)=>b[1]-a[1]);p.textContent=label+': '+(values.map(([k,v])=>k+' ('+(v*100).toFixed(1)+'%)').join(', ')||'No score above threshold');entry.append(p);}
    if(row.ambiguous){const p=document.createElement('p');p.textContent='Ambiguous evidence: multiple labels exceed the threshold.';entry.append(p);}
    target.append(entry);
  }
}
function show(){
  $('results').hidden=false;$('caption').textContent=result.caption;$('generation').textContent=result.generation.replaceAll('_',' ');
  const e=result.evidence,p=result.performance;
  $('total-time').textContent='Total processing time: '+p.total_seconds.toFixed(2)+' s';
  $('warnings').textContent=(e.warnings||[]).join('\n');$('evidence').textContent=JSON.stringify(e,null,2);
  $('transcript').textContent=(e.whisper||[]).map(x=>x.text||'').join(' ')||'No transcription available.';
  $('context').textContent=result.text_context||result.semantic_context||'No supported semantic context.';$('tone').textContent=result.textual_tone||'No supported textual tone.';
  estimates('voice',e.wavlm,[['age','Age group'],['gender','Voice label']]);estimates('emotion',e.wav2vec2,[['scores','Vocal expression']]);
  const devices=Object.values(p.models).filter(x=>x.status==='ready').map(x=>x.device).filter((v,i,a)=>v&&a.indexOf(v)===i).join(' / ');
  $('metrics').replaceChildren(...[[p.total_seconds.toFixed(2)+' s','Initial analysis time'],[p.real_time_factor.toFixed(3),'Real-Time Factor'],[p.cache_hit?'Hit':'Miss','Evidence cache'],[devices||'Not resident','Currently loaded devices']].map(([value,label])=>{const d=document.createElement('div');d.className='metric';const a=document.createElement('strong'),b=document.createElement('span');a.textContent=value;b.textContent=label;d.append(a,b);return d;}));
  const sounds={};for(const row of e.beats||[])for(const [label,score] of Object.entries(row.scores||{}))sounds[label]=Math.max(sounds[label]||0,score);
  const ranked=Object.entries(sounds).sort((a,b)=>b[1]-a[1]);const top=ranked.slice(0,12);
  renderChart('sounds-chart',top.map(x=>x[0]),top.map(x=>x[1]),'Score','#79bdab');$('sound-list').textContent=ranked.map(([k,v])=>k+': '+v.toFixed(3)).join(' · ')||'No accepted environmental predictions.';
  renderChart('times-chart',Object.keys(p.per_model_seconds).map(k=>names[k]||k),Object.values(p.per_model_seconds),'Seconds','#84b7d8');$('times-list').textContent=Object.entries(p.per_model_seconds).map(([k,v])=>(names[k]||k)+': '+v.toFixed(2)+' s').join(' · ');
  if(p.audio_workers>1)$('times-list').textContent+=' · Parallel stage durations overlap.';
  $('regeneration-time').textContent=result.caption_regeneration?'Latest caption regeneration: '+result.caption_regeneration.seconds.toFixed(2)+' s; acoustic evidence reused.':'';
  $('timeline').replaceChildren();
  const intervals=[...(e.silero_vad||[]).map(x=>({...x,speech:true})),...(e.non_speech_intervals||[])].sort((a,b)=>a.start-b.start);
  for(const x of intervals){const d=document.createElement('div');d.className=x.speech?'speech':'nonspeech';d.style.width=((x.end-x.start)/e.duration_seconds*100)+'%';d.title=(x.speech?'Speech':'Non-speech')+' '+x.start.toFixed(2)+'–'+x.end.toFixed(2)+' s';$('timeline').append(d);}
  $('timeline-label').textContent=e.silero_vad===undefined?'VAD unavailable; speech status is unknown.':'Purple: speech · Green: non-speech. '+intervals.map(x=>(x.speech?'Speech ':'Non-speech ')+x.start.toFixed(1)+'–'+x.end.toFixed(1)+' s').join('; ');
  loadModels();
}
$('regenerate').onclick=async()=>{busy=true;syncControls();notice('');try{await api('/api/caption/'+job,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({output_language:'en'})});poll(++pollToken);}catch(e){notice(e.message);busy=false;syncControls();}};
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText(result.caption);notice('Caption copied.');}catch{notice('Clipboard unavailable; select and copy the caption.');}};
$('download').onclick=()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='audio-analysis.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
$('delete').onclick=async()=>{busy=true;syncControls();try{await removeJob();clearResults();notice('Server audio, results and evidence cache deleted. The local preview remains available.');}catch(e){notice(e.message);}finally{busy=false;syncControls();}};
async function loadModels(){try{const models=await api('/api/models');$('models').replaceChildren(...Object.entries(models).map(([name,state])=>{const p=document.createElement('p');p.textContent=(names[name]||name)+': '+state.status;return p;}));}catch(e){notice(e.message);}}
window.addEventListener('pagehide',()=>{clearTimeout(pollTimer);pollToken++;recorder.dispose();clearAudioPreview();});
stages();syncControls();loadModels();
