// node video/record_dashboard.mjs <empty folder for a Chrome profile>   (host/live.py must be running)
// Records the live dashboard with headless Chrome while a scripted demo runs.
import {spawn} from 'node:child_process'; import fs from 'node:fs';
const dir='build/video/dash'; for(const f of fs.readdirSync(dir)) fs.unlinkSync(dir+'/'+f);
const ch=spawn('google-chrome',['--headless=new','--remote-debugging-port=9333','--user-data-dir='+process.argv[2],'--window-size=1280,760','--force-device-scale-factor=1.5','--hide-scrollbars','http://localhost:8790/'],{stdio:'ignore'});
const sleep=ms=>new Promise(r=>setTimeout(r,ms)); let list; for(let i=0;i<40;i++){try{list=await(await fetch('http://127.0.0.1:9333/json')).json();if(list.some(x=>x.type=='page'))break}catch{}await sleep(250)}
const ws=new WebSocket(list.find(x=>x.type=='page').webSocketDebuggerUrl); await new Promise(r=>ws.onopen=r);
let id=0;const wait={};const cmd=(method,params={})=>new Promise(r=>{wait[++id]=r;ws.send(JSON.stringify({id,method,params}))});
const log=[];let n=0,rec=false;ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id){wait[m.id]?.(m.result);return}
 if(m.method=='Page.screencastFrame'){if(rec){const f=String(n++).padStart(5,'0')+'.jpg';fs.writeFileSync(dir+'/'+f,Buffer.from(m.params.data,'base64'));log.push([f,m.params.metadata.timestamp])}cmd('Page.screencastFrameAck',{sessionId:m.params.sessionId})}};
const js=x=>cmd('Runtime.evaluate',{expression:x,awaitPromise:true});
await cmd('Page.enable');await cmd('Emulation.setDeviceMetricsOverride',{width:1280,height:760,deviceScaleFactor:1.5,mobile:false});
const slide=(i,v)=>js(`$('${i}').value=${v};$('${i}').oninput({target:$('${i}')})`);
const press=q=>js(`(async()=>{const b=document.querySelector('${q}');b.style.outline='3px solid #fff';b.click();setTimeout(()=>b.style.outline='',500)})()`);
await js(`send('restart')`);await slide('target',150);await sleep(5000);
await cmd('Page.startScreencast',{format:'jpeg',quality:90,maxWidth:1920,maxHeight:1140});rec=true;const t0=Date.now()/1000,ev=[];const mark=s=>ev.push([s,Date.now()/1000-t0]);
await sleep(1200);mark('target');await slide('target',300);await sleep(3000);mark('load');await slide('load',5);await sleep(3500);await slide('load',0);await sleep(1500);
mark('encoder');await press('button[data-v=enc_freeze]');await sleep(4000);mark('restart');await press('button[data-c=restart]');await sleep(3200);
mark('jam');await press('button[data-c=jam]');for(let i=0;i<100;i++){const r=await js(`$('fault').textContent`);if(r.result.value=='STALL')break;await sleep(200)}mark('stall');await sleep(4500);mark('end');rec=false;
await js(`send('restart')`);await sleep(4500);await slide('load',4);await sleep(1500);
const s=await cmd('Page.captureScreenshot',{format:'png'});fs.writeFileSync('docs/images/dashboard.png',Buffer.from(s.data,'base64'));await slide('load',0);
fs.writeFileSync('build/video/dash.json',JSON.stringify({log,ev}));console.log(n,'frames',JSON.stringify(ev));ws.close();ch.kill();process.exit(0);
