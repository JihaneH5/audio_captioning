// Software-only PCM fixtures: validate the browser WAV encoder, never model predictions.
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {encodeWav}=require('../static/js/audio-recorder.js');
test('mono PCM16 WAV header and clipped sample values',()=>{
 const view=new DataView(encodeWav(new Float32Array([-2,-1,0,.5,1,2]),16000));
 const text=(start,n)=>String.fromCharCode(...new Uint8Array(view.buffer,start,n));
 assert.equal(text(0,4),'RIFF');assert.equal(text(8,4),'WAVE');assert.equal(text(12,4),'fmt ');
 assert.equal(view.getUint16(22,true),1);assert.equal(view.getUint32(24,true),16000);
 assert.equal(view.getUint32(28,true),32000);assert.equal(view.getUint16(34,true),16);
 assert.equal(text(36,4),'data');assert.equal(view.getUint32(40,true),12);
 assert.deepEqual(Array.from({length:6},(_,i)=>view.getInt16(44+i*2,true)),[-32768,-32768,0,16384,32767,32767]);
});
test('reject empty and non-finite recording samples',()=>{
 assert.throws(()=>encodeWav(new Float32Array(),16000));
 assert.throws(()=>encodeWav(new Float32Array([NaN]),16000));
 assert.throws(()=>encodeWav(new Float32Array([0]),0));
});
