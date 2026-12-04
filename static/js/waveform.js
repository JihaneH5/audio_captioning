let waveform, audioURL;
window.clearAudioPreview = () => {
  if(waveform){waveform.destroy();waveform=null;}
  const player=document.getElementById('player');player.pause();player.removeAttribute('src');player.load();
  if(audioURL){URL.revokeObjectURL(audioURL);audioURL=null;}
  document.getElementById('waveform').replaceChildren();
  document.getElementById('audio-preview').hidden=true;
};
window.previewAudio = (file,onDuration,onError) => {
  clearAudioPreview();audioURL=URL.createObjectURL(file);
  const player=document.getElementById('player');player.src=audioURL;
  document.getElementById('audio-preview').hidden=false;
  document.getElementById('duration').textContent='Reading duration…';
  player.onloadedmetadata=()=>{
    const seconds=player.duration;
    document.getElementById('duration').textContent=Number.isFinite(seconds)?seconds.toFixed(1)+' seconds':'Duration checked on server';
    onDuration(seconds);
  };
  player.onerror=()=>onError('Browser preview unavailable. The server can still validate your WAV/FLAC file.');
  if(window.WaveSurfer){
    waveform=WaveSurfer.create({container:'#waveform',waveColor:'#a9dcd3',progressColor:'#0a8e85',cursorColor:'#12303a',height:110,barWidth:3,barGap:2,barRadius:3,media:player});
    waveform.on('error',()=>onError('Waveform preview unavailable. You can still submit the file for server validation.'));
  }else document.getElementById('waveform').textContent='Waveform library unavailable. Use the audio player below.';
};
