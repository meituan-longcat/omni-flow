// Optional real-browser check. Pass a JSON array produced by VideoSegmentEncoder.
import assert from 'node:assert/strict';
import http from 'node:http';
import fs from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright');
const fixture = JSON.parse(await fs.readFile(process.argv[2], 'utf8'));
const webRoot = fileURLToPath(new URL('../../../deploy/webui/', import.meta.url));
const model = {id:'solar-h3-stream',family:'solar-h3',task:'video_generation',mode:'interactive',label:'SolarWM H3',
  service_id:'entry',capabilities:{input_modalities:['text','image'],output_modalities:['video'],streaming_video:true,interactive_camera:true},
  realtime:{enabled:false,vad:{enabled:false},video:{enabled:false}},request_defaults:{graph_name:'generate_stream_video'}};
const catalog = {models:[model],services:[{id:'entry',status:'running',capabilities:model.capabilities}],issues:[],fingerprint:'video-browser-test'};
let controls = [], stops = 0;
const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://localhost');
  let body = '';
  for await (const part of req) body += part;
  const json = (obj) => {res.setHeader('Content-Type','application/json');res.end(JSON.stringify(obj));};
  if (url.pathname === '/api/entry') return json({ok:true,entry_url:'http://127.0.0.1:8181'});
  if (url.pathname === '/api/catalog') return json(catalog);
  if (url.pathname === '/api/upload') return json({path:'/tmp/first.png',ok:true});
  if (url.pathname === '/api/video/control') {
    const command=JSON.parse(body).camera_command; controls.push(command);
    return json({accepted:true,sequence_no:command.sequence_no,earliest_chunk:1});
  }
  if (url.pathname === '/api/interrupt') {stops++;return json({ok:true});}
  if (url.pathname === '/api/video/stream') {
    const generation=JSON.parse(body).input_request.generation_id;
    res.setHeader('Content-Type','application/x-ndjson');
    const send=(event)=>res.write(JSON.stringify({schema:'omni.video.stream.v1',generation_id:generation,...event})+'\n');
    send({type:'started',interactive:true});
    let index=0;
    const timer=setInterval(()=>{
      if (index < fixture.length) {
        send({...fixture[index],type:'segment',sequence_no:index,frame_start:index*17,fps:24,first_segment_ms:100,elapsed_ms:index*300+100}); index++;
      } else {
        send({type:'completed',frame_count:index*17,segment_count:index});
        send({type:'finish'});res.end();clearInterval(timer);
      }
    },350);
    res.on('close',()=>clearInterval(timer));
    return;
  }
  if (url.pathname.startsWith('/api/')) return json({ok:true,models:[model],services:[],data:[model],issues:[]});
  const file=path.join(webRoot,url.pathname==='/'?'static/index.html':url.pathname);
  try {res.setHeader('Content-Type',file.endsWith('.js')?'text/javascript':file.endsWith('.css')?'text/css':file.endsWith('.html')?'text/html':'application/octet-stream');res.end(await fs.readFile(file));}
  catch {res.statusCode=404;res.end();}
});
await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
const browser = await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_EXECUTABLE || undefined,
  args:['--no-sandbox','--no-zygote','--single-process','--disable-gpu']});
try {
  const page=await browser.newPage({viewport:{width:1280,height:900}});
  const errors=[];page.on('pageerror',error=>errors.push(error.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.locator('#tab-streaming-video').click();
  await page.waitForFunction(()=>!document.querySelector('#sv-start').disabled);
  await page.locator('#sv-prompt').fill('Move through a sunny room.');
  await page.locator('#sv-image').setInputFiles({name:'first.png',mimeType:'image/png',buffer:Buffer.from('placeholder')});
  await page.locator('#sv-start').click();
  await page.waitForFunction(()=>document.querySelector('#sv-control').textContent.includes('Input'));
  await page.locator('#sv-stage').focus();
  await page.keyboard.down('KeyW');
  await page.waitForTimeout(250);
  await page.keyboard.up('KeyW');
  const stage=await page.locator('#sv-stage').boundingBox();
  await page.mouse.move(stage.x+100,stage.y+100);await page.mouse.down();
  await page.mouse.move(stage.x+160,stage.y+110,{steps:4});await page.mouse.up();
  await page.waitForFunction(()=>document.querySelector('#sv-player').currentTime>.1);
  assert.equal(await page.locator('#sv-start').isDisabled(),true,'playback must begin before generation finishes');
  await page.waitForFunction(()=>document.querySelector('#sv-status').textContent.startsWith('Generation complete'),null,{timeout:15000});
  assert(controls.some(c=>c.move[2]===1),'W must reach camera control');
  assert(controls.some(c=>Math.abs(c.yaw)>0),'mouse must reach camera control');
  assert(controls.some(c=>c.move.every(x=>x===0)),'released movement must reach backend');
  const playback=await page.locator('#sv-player').evaluate(v=>({frames:v.getVideoPlaybackQuality().totalVideoFrames,error:v.error?.message,duration:v.duration,width:v.videoWidth}));
  assert(!playback.error,playback.error);assert(playback.frames>0);assert(playback.width===fixture[0].test_width);
  assert(Math.abs(playback.duration-fixture.length*17/24)<.01,'segments must have contiguous timestamps');
  await page.screenshot({path:process.env.VIDEO_SCREENSHOT || '/tmp/solar-video-tab.png'});
  await page.locator('#sv-start').click();
  await page.waitForFunction(()=>document.querySelector('#sv-status').textContent==='Generating…');
  await page.locator('#sv-stop').click();
  await page.waitForFunction(()=>!document.querySelector('#sv-start').disabled);
  assert(stops>0,'Stop must abort the backend');
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({ok:true,playback,controls:controls.length,stops}));
} finally {await browser.close();server.closeAllConnections();await new Promise(resolve=>server.close(resolve));}
