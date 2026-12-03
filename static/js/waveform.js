let waveform, audioURL;
window.previewAudio = file => {
  if (waveform) waveform.destroy();
  if (audioURL) URL.revokeObjectURL(audioURL);
  audioURL = URL.createObjectURL(file);
  const player = document.getElementById('player'); player.src = audioURL; player.hidden = false;
  player.onloadedmetadata = () => {document.getElementById('duration').textContent = Number.isFinite(player.duration) ? player.duration.toFixed(1)+' seconds' : 'Duration unavailable';};
  if (window.WaveSurfer) waveform = WaveSurfer.create({container:'#waveform',waveColor:'#b0c5e4',progressColor:'#507ab2',height:70,media:player});
};
