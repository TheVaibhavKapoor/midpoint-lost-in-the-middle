// Usage: node render_narrated.js WORKDIR [stills t1 t2 ...]
// Injects WORKDIR/timeline.json into narrated.html, then renders frames (30 fps) or stills.
const {chromium}=require('playwright'); const fs=require('fs'); const path=require('path');
(async()=>{
  const W=path.resolve(process.argv[2]); const tl=fs.readFileSync(path.join(W,'timeline.json'),'utf8');
  const html=fs.readFileSync(path.join(__dirname,'narrated.html'),'utf8').replace('/*TIMELINE*/null',tl);
  const page=path.join(W,'page.html'); fs.writeFileSync(page,html);
  const b=await chromium.launch(); const p=await b.newPage({viewport:{width:1920,height:1080}});
  await p.goto('file://'+page); await p.evaluate(()=>document.fonts.ready);
  if(process.argv[3]==='stills'){ for(const t of process.argv.slice(4).map(Number)){ await p.evaluate(t=>renderAt(t),t); await p.screenshot({path:path.join(W,`still-${t}.png`)}); } }
  else { const N=Math.round(JSON.parse(tl).duration*30); fs.mkdirSync(path.join(W,'frames'),{recursive:true});
    for(let i=0;i<N;i++){ await p.evaluate(t=>renderAt(t),i/30); await p.screenshot({path:path.join(W,'frames',`f${String(i).padStart(5,'0')}.png`)}); }
    console.log('frames done',N); }
  await b.close(); })();
