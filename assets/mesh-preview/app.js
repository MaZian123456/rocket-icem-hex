function buildPresets(){
  const bar=$('presets');bar.replaceChildren();
  let labels=mode?section.data?.spots.map(t=>t[0]):surface.views.map(v=>v.label);
  if(!labels)return;
  labels.forEach((label,i)=>{
    const b=button(bar,label,()=>mode?section.fit(i):surface.choose(i).catch(problem));
    press(b,mode?section.position===i:currentView===i);
    if(b.getAttribute('aria-pressed')==='true')requestAnimationFrame(()=>{if(b.offsetLeft+b.offsetWidth>bar.clientWidth)bar.scrollLeft=b.offsetLeft-15});
  });
}
function setTool(name=''){
  const t=tool;tool=name;press('frame',name==='frame');press('ruler',name==='ruler');press('probe',name==='probe');
  hud.classList.toggle('cross',!!name);$('viewMenu').hidden=true;
  if(t==='ruler'&&t!==name)section.clear();
  const parts=name==='probe'?[['probe','点选物面上的剖切位置'],['close','Esc 退出']]:name==='ruler'?[['ruler','点两个位置测距'],['close','Esc 退出']]:name==='frame'?[['frame','拖出矩形放大'],['close','Esc 退出']]:mode?[['move','拖动平移'],['zoom','滚轮缩放'],['ruler','M 测距']]:[['mouse','左键旋转'],['move','右键平移'],['zoom','滚轮缩放']];
  $('tips').innerHTML=parts.map(([id,t])=>'<span>'+icon(id)+t+'</span>').join('');
  schedule();
}
function layout(){
  if(!stage.clientWidth||!stage.clientHeight)return;
  const w=stage.clientWidth,h=stage.clientHeight,ratio=clamp(window.devicePixelRatio||1,1,2);
  if(width===w&&height===h&&dpr===ratio)return;
  if(width&&height){
    const f=Math.min(w,h)/Math.min(width,height);
    for(const cam of [surface.camera,section.camera]){
      cam.k*=f;
      if('sx' in cam){cam.sx*=f;cam.sy*=f}
    }
  }
  width=w;height=h;dpr=ratio;
  for(const c of [$('solid'),$('cpu'),$('slice'),hud]){
    c.width=Math.round(width*dpr);c.height=Math.round(height*dpr);
  }
  schedule();
}
function draw(){
  if(mode)section.draw();
  else if(started)surface.draw();
}
const current=()=>mode?section:surface;
async function switchMode(next){
  if(!ready||next===mode)return;
  endPointer();mode=next;setTool('');notice('');busy('');$('cursor').hidden=true;
  press('surfaceMode',!mode);press('sectionMode',mode);
  $('surfaceSide').hidden=!!mode;$('sectionSide').hidden=!mode;
  $('solid').hidden=!!mode||!surface.isGL;$('cpu').hidden=!!mode||surface.isGL;$('slice').hidden=!mode;
  $('orientation').hidden=!!mode;$('probe').hidden=!!mode;stage.classList.remove('detail');$('ruler').hidden=!mode;$('cutTitle').hidden=!mode;
  stage.classList.toggle('cutting',!!mode);stage.classList.toggle('paper',!!mode&&$('light').checked);$('sidebar').scrollTop=0;
  ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,hud.width,hud.height);$('stat').textContent='';
  if(mode){
    if(!section.ready)await section.choose(0);else section.sync();
  }else surface.sync();
  buildPresets();schedule();
}
function fitView(){
  setTool('');
  if(!mode)surface.fit();else if(section.data)section.fit(section.data.spots.length-1);
}
function resetView(){
  setTool('');
  if(!mode)surface.reset();else if(section.data)section.fit(section.position);
}
function endPointer(){
  drag=null;hud.classList.remove('drag');$('shade').hidden=true;
}
const fingers=new Map();
function events(){
  const xy=e=>{const b=hud.getBoundingClientRect();return [e.clientX-b.left,e.clientY-b.top]};
  hud.oncontextmenu=e=>e.preventDefault();
  hud.onpointerdown=e=>{
    if(!ready)return;
    if(e.button===2&&tool){setTool('');return}
    e.preventDefault();hud.setPointerCapture(e.pointerId);$('viewMenu').hidden=true;
    const [x,y]=xy(e);fingers.set(e.pointerId,[x,y]);
    if(fingers.size>=2){drag=null;return}
    drag={x,y,x0:x,y0:y,id:e.pointerId,pan:e.shiftKey||e.button!==0||!!mode};
    if(!tool)hud.classList.add('drag');
  };
  hud.onpointermove=e=>{
    const [x,y]=xy(e);
    if(fingers.has(e.pointerId)){
      const old=fingers.get(e.pointerId);fingers.set(e.pointerId,[x,y]);
      if(fingers.size===2){
        const [u,v]=Array.from(fingers.entries()).find(t=>t[0]!==e.pointerId)[1];
        current().zoom(u,v,Math.hypot(u-x,v-y)/Math.max(1,Math.hypot(u-old[0],v-old[1])));return;
      }
    }
    if(!drag||e.pointerId!==drag.id){if(mode)section.hover(x,y);return}
    const a=x-drag.x,b=y-drag.y;drag.x=x;drag.y=y;
    if(tool==='frame'){
      $('shade').hidden=false;
      Object.assign($('box').style,{left:Math.min(drag.x0,x)+'px',top:Math.min(drag.y0,y)+'px',width:Math.abs(x-drag.x0)+'px',height:Math.abs(y-drag.y0)+'px'});
    }else if(tool==='probe')return;
    else if(tool==='ruler')section.hover(x,y);
    else if(drag.pan)current().pan(a,b);
    else surface.rotate(a,b);
  };
  hud.onpointerup=e=>{
    fingers.delete(e.pointerId);if(!drag||e.pointerId!==drag.id)return;
    const {x0,y0}=drag,[x,y]=xy(e),dx=Math.abs(x-x0),dy=Math.abs(y-y0);
    endPointer();
    if(tool==='frame'){
      if(dx>=4&&dy>=4)current().center((x0+x)*.5,(y0+y)*.5,.94*Math.min(width/dx,height/dy));else current().center(x,y);
      setTool('');
    }else if(tool==='probe')customCuts.pickPoint(surface.center(x,y,1,true));
    else if(tool==='ruler')section.mark(x,y);
    schedule();
  };
  hud.onpointercancel=e=>{fingers.delete(e.pointerId);endPointer()};
  hud.onpointerleave=()=>{if(mode)section.leave()};
  hud.ondblclick=e=>{if(!tool)current().center(...xy(e),2)};
  hud.addEventListener('wheel',e=>{
    e.preventDefault();const [x,y]=xy(e);
    current().zoom(x,y,Math.exp(clamp(-e.deltaY*(e.deltaMode?16:1)*.002,-.9,.9)));if(mode)section.hover(x,y);
  },{passive:false});
  $('surfaceMode').onclick=()=>switchMode(0).catch(problem);
  $('sectionMode').onclick=()=>switchMode(1).catch(problem);
  $('fit').onclick=fitView;$('reset').onclick=resetView;
  $('plus').onclick=()=>current().zoom(width*.5,height*.5,1.55);
  $('minus').onclick=()=>current().zoom(width*.5,height*.5,1/1.55);
  $('orientation').onclick=()=>{$('viewMenu').hidden=!$('viewMenu').hidden};
  $('probe').onclick=()=>setTool(tool==='probe'?'':'probe');
  $('frame').onclick=()=>setTool(tool==='frame'?'':'frame');
  $('ruler').onclick=()=>setTool(tool==='ruler'?'':'ruler');
  $('menu').onclick=()=>document.body.classList.toggle('noside');
  $('scrim').onclick=closePanelOnSmall;
  for(const name of ['strength','weight']){slide(name);$(name).oninput=()=>{slide(name);schedule()}}
  $('colors').onchange=schedule;
  $('edges').onchange=()=>{$('strength').disabled=!$('edges').checked;schedule()};
  $('guide').onclick=()=>$('help').showModal();
  $('close').onclick=()=>$('help').close();
  $('full').onclick=async()=>{
    try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}catch{notice('浏览器无法进入全屏，可按 F11')}
  };
  document.onfullscreenchange=()=>{$('full').innerHTML=icon(document.fullscreenElement?'collapse':'expand')};
  document.addEventListener('keydown',e=>{
    if(e.ctrlKey||e.altKey||e.metaKey||$('help').open||$('probeDialog').open||e.target.tagName==='INPUT'&&e.key!=='Escape')return;
    const key=e.key.toLowerCase();
    if(key==='escape'){endPointer();fingers.clear();setTool('');notice('');closePanelOnSmall();return}
    const act={'1':'surfaceMode','2':'sectionMode',b:'menu',p:mode||cfg.embeddedOnly?null:'probe',w:'frame',r:'reset',m:mode?'ruler':null,f:'full',s:'snapshot',h:'guide',home:'fit','=':'plus','+':'plus','-':'minus'}[key];
    if(act){e.preventDefault();$(act).click()}
  });
  $('snapshot').onclick=()=>snapshot().catch(problem);
}
function phiText(){
  const a=cfg.angle;return a==null?'':(a>0?'+':a<0?'−':'')+Math.abs(a)+'°';
}
async function snapshot(){
  if(!ready||!$('busy').hidden)return;
  $('snapshot').disabled=true;
  try{
    draw();await tick();
    if(!mode&&!surface.isGL){
      const until=performance.now()+15000;
      while(!surface.stable){if(performance.now()>until)throw Error('画面还在绘制中，稍后再试。');await tick()}
    }
    const c=document.createElement('canvas'),g=c.getContext('2d'),light=mode&&$('light').checked;
    c.width=hud.width;c.height=hud.height;g.scale(dpr,dpr);
    const bg=g.createRadialGradient(width*.5,height*.4,0,width*.5,height*.4,Math.max(width,height)*.79);
    bg.addColorStop(0,'#203a50');bg.addColorStop(1,'#0a1727');
    g.fillStyle=light?'#f9fbfc':bg;g.fillRect(0,0,width,height);g.drawImage(current().canvas,0,0,width,height);
    if(mode)g.drawImage(hud,0,0,width,height);
    const fade=(top,y1,y2)=>{
      const sh=g.createLinearGradient(0,y1,0,y2);
      sh.addColorStop(0,light?'rgba(255,255,255,.94)':'rgba(8,23,39,.94)');
      sh.addColorStop(1,light?'rgba(255,255,255,0)':'rgba(8,23,39,0)');
      g.fillStyle=sh;g.fillRect(0,top,width,Math.abs(y2-y1));
    };
    fade(0,0,76);fade(height-72,height,height-72);
    g.fillStyle=light?'#183044':'#ecf4f8';g.strokeStyle=g.fillStyle;
    g.font='600 16px "Segoe UI","Microsoft YaHei UI",sans-serif';
    g.fillText([cfg.model,phiText(),mode?'体网格切面':'表面网格',current().title].filter(Boolean).join('   ·   '),22,32,width-44);
    g.font='13px "Segoe UI","Microsoft YaHei UI",sans-serif';g.fillText(cfg.name,22,height-22,width*.55);
    const info=scaleInfo(current().camera.k),left=width-25-info.len;
    g.beginPath();g.moveTo(left,height-26);g.lineTo(left,height-20);g.lineTo(width-25,height-20);g.lineTo(width-25,height-26);g.stroke();
    g.textAlign='center';g.fillText((!mode&&surface.camera.q?'≈ ':'')+info.text,left+info.len*.5,height-32);
    const blob=await new Promise(ok=>c.toBlob(ok,'image/png'));
    if(!blob)throw Error('浏览器无法生成快照');
    const url=URL.createObjectURL(blob),a=elem('a','',document.body);
    a.href=url;a.download=cfg.name.replace(/\.(msh|cgns)$/i,'')+'_'+current().title.replace(/[\\/:*?"<>|]/g,'_')+'.png';
    a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),15000);
  }finally{$('snapshot').disabled=false}
}
async function init(){
  document.querySelectorAll('[data-icon]').forEach(el=>el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon)));
  $('model').textContent=cfg.model;$('model').title=cfg.name;
  if(cfg.angle!=null){$('phi').hidden=false;elem('small','',$('phi'),'Φ');$('phi').append(phiText())}
  $('file').textContent=cfg.name;$('file').title=cfg.name;$('cells').textContent=num(cfg.cells)+' HEX8';$('nodes').textContent=num(cfg.nodes)+' 节点';
  $('facts').textContent=(cfg.info?cfg.info+' ':'')+'数据取自同版 '+(cfg.sourceFormat||'MSH')+'，长度以 mm 显示。表面显示原始四边形边，截线由平面与网格面求交得到，斜切时可能出现非四边形。内置坐标按 '+val(1/cfg.scale,7)+' mm 存储。测距仅用于查看，首层高度以壁面法向检查为准。';
  closePanelOnSmall();layout();new ResizeObserver(layout).observe(stage);
  window.addEventListener('resize',layout);events();setTool('');section.init();customCuts.init();
  await surface.init();started=true;ready=true;busy('');schedule();
}
window.addEventListener('DOMContentLoaded',()=>init().catch(problem),{once:true});

