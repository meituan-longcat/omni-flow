import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
const media = await import('data:text/javascript;base64,' + fs.readFileSync(new URL('./realtime_media.js',import.meta.url)).toString('base64'));

test('optional canvas luma feature declares dimensions/version and bounded values', () => {
  // Pixel input contract only. This does not emulate a browser resize or claim
  // equality with the retired OpenCV JPEG/AREA feature.
  const colors = [255,0,0,255,0,255,0,255,0,0,255,255,255,255,255,255];
  const rgba = Uint8ClampedArray.from(Array.from({length:576*4},(_,i)=>colors[i%colors.length]));
  const calls=[];
  const context={drawImage:(...args)=>calls.push(args),getImageData:()=>({data:rgba})};
  const feature={getContext:()=>context};
  const signature=media.realtimeVideoSignature({width:960,height:540},feature);
  assert.equal(signature.version,'canvas_rgba_luma_v1');
  assert.equal(signature.width,32);assert.equal(signature.height,18);
  assert.equal(signature.values.length,576);
  assert.deepEqual(signature.values.slice(0,4),[76,150,29,255]);
  assert.ok(signature.values.every(value=>Number.isInteger(value)&&value>=0&&value<=255));
  assert.equal(context.imageSmoothingQuality,'high');assert.equal(calls.length,1);
  assert.equal(media.realtimeVideoSignature({width:0,height:540},feature),null);
  assert.equal(media.realtimeVideoSignature({width:4097,height:540},feature),null);
  assert.equal(media.realtimeVideoSignature({width:32,height:18},{getContext:()=>null}),null);
});

test('camera encoding bounds configuration and preserves aspect ratio', () => {
  const canvas={getContext:()=>({drawImage(){}}),toDataURL:()=> 'data:image/jpeg;base64,frame'};
  const video={videoWidth:8192,videoHeight:4096};
  assert.equal(media.encodeRealtimeVideoFrame(video,canvas,{max_edge:1e10}),'frame');
  assert.equal(canvas.width,4096);assert.equal(canvas.height,2048);
  media.encodeRealtimeVideoFrame(video,canvas,{max_edge:'invalid'});
  assert.equal(canvas.width,960);assert.equal(canvas.height,480);
});
