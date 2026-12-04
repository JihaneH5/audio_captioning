/* Browser microphone capture. Only recorded audio is converted; uploads stay unchanged. */
(function (root) {
  'use strict';
  function encodeWav(samples, sampleRate) {
    if (!samples.length || !Number.isInteger(sampleRate) || sampleRate <= 0) throw new Error('Invalid recording');
    const buffer = new ArrayBuffer(44 + samples.length * 2), view = new DataView(buffer);
    const text = (offset, value) => { for (let i=0;i<value.length;i++) view.setUint8(offset+i,value.charCodeAt(i)); };
    text(0,'RIFF');view.setUint32(4,36+samples.length*2,true);text(8,'WAVE');text(12,'fmt ');
    view.setUint32(16,16,true);view.setUint16(20,1,true);view.setUint16(22,1,true);
    view.setUint32(24,sampleRate,true);view.setUint32(28,sampleRate*2,true);view.setUint16(32,2,true);view.setUint16(34,16,true);
    text(36,'data');view.setUint32(40,samples.length*2,true);
    for(let i=0;i<samples.length;i++) {
      if(!Number.isFinite(samples[i])) throw new Error('Invalid recording samples');
      const value=Math.max(-1,Math.min(1,samples[i]));
      view.setInt16(44+i*2,Math.round(value<0?value*32768:value*32767),true);
    }
    return buffer;
  }
  class AudioRecorder {
    constructor({maxDuration,onState,onFile,onError}) { Object.assign(this,{maxDuration,onState,onFile,onError});this.state='idle'; }
    update(state,seconds=0) { this.state=state;this.onState(state,seconds); }
    async start() {
      if(this.state!=='idle') return;
      this.update('requesting');
      try {
        if(!navigator.mediaDevices?.getUserMedia || !root.MediaRecorder) throw new Error('Microphone recording needs a supported browser on localhost or HTTPS.');
        this.stream=await navigator.mediaDevices.getUserMedia({audio:true});
        this.chunks=[];this.recorder=new MediaRecorder(this.stream);
        this.recorder.ondataavailable=e=>{if(e.data.size)this.chunks.push(e.data);};
        this.recorder.onerror=()=>{this.failed=true;this.stop();};
        this.recorder.onstop=()=>this.finish();
        this.failed=false;this.started=performance.now();this.recorder.start(250);this.update('recording');
        this.timer=setInterval(()=>this.onState('recording',(performance.now()-this.started)/1000),250);
        this.limit=setTimeout(()=>this.stop(),this.maxDuration*1000);
      } catch(e) { this.release();this.update('idle');this.onError(e.name==='NotAllowedError'?'Microphone access denied. Allow it in your browser or import a WAV/FLAC file.':e.message); }
    }
    stop() {
      if(this.state!=='recording')return;
      this.update('encoding');clearInterval(this.timer);clearTimeout(this.limit);
      if(this.recorder?.state!=='inactive')this.recorder.stop();
      this.stream?.getTracks().forEach(t=>t.stop());
    }
    release() { clearInterval(this.timer);clearTimeout(this.limit);this.stream?.getTracks().forEach(t=>t.stop());this.stream=null; }
    async finish() {
      let context;
      try {
        this.release();
        if(this.failed)throw new Error('Recording failed. Please try again or import a file.');
        context=new (root.AudioContext||root.webkitAudioContext)();
        const blob=new Blob(this.chunks,{type:this.recorder.mimeType});
        const decoded=await context.decodeAudioData(await blob.arrayBuffer());
        if(decoded.duration<.1)throw new Error('Recording is too short. Record at least a moment of audio.');
        const frames=Math.min(decoded.length,Math.floor(this.maxDuration*decoded.sampleRate));
        const mono=new Float32Array(frames);
        for(let channel=0;channel<decoded.numberOfChannels;channel++) {
          const data=decoded.getChannelData(channel);
          for(let i=0;i<frames;i++)mono[i]+=data[i]/decoded.numberOfChannels;
        }
        const wav=encodeWav(mono,decoded.sampleRate);
        const file=new File([wav],'microphone-recording.wav',{type:'audio/wav'});
        this.update('idle');this.onFile(file);
      } catch(e) {this.update('idle');this.onError('Could not prepare the recording: '+e.message);}
      finally {this.chunks=[];if(context)await context.close();}
    }
    dispose() {if(this.recorder){this.recorder.onstop=null;if(this.recorder.state==='recording')this.recorder.stop();}this.release();}
  }
  root.AudioRecorder=AudioRecorder;
  if(typeof module!=='undefined')module.exports={encodeWav};
})(typeof window==='undefined'?globalThis:window);
