const $=id=>document.getElementById(id), cfg=JSON.parse($('config').textContent);
const labels=['X','Y','Z'], deg=Math.PI/180;
const num=n=>Number(n).toLocaleString('en-US'), val=(x,d=3)=>Number(x.toFixed(d)).toLocaleString('en-US',{maximumFractionDigits:d});
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v)), add=(a,b)=>a.map((v,i)=>v+b[i]), sub=(a,b)=>a.map((v,i)=>v-b[i]), mul=(a,k)=>a.map(v=>v*k);
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0), cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const norm=a=>Math.hypot(...a), unit=a=>mul(a,1/(norm(a)||1)), mix=(a,b,t)=>add(mul(a,1-t),mul(b,t));
const spin=(p,n,t)=>add(add(mul(p,Math.cos(t)),mul(cross(n,p),Math.sin(t))),mul(n,dot(n,p)*(1-Math.cos(t))));
const extent=b=>sub(b.slice(3),b.slice(0,3)), middle=b=>mix(b.slice(0,3),b.slice(3),.5);
const color=s=>[1,3,5].map(i=>parseInt(s.slice(i,i+2),16)/255);
const allCorners=b=>Array.from({length:8},(_,i)=>[b[(i&1)?3:0],b[(i&2)?4:1],b[(i&4)?5:2]]);
const W3=cfg.surfaces,groups=Array.from(new Set(W3.map(z=>z.group)));
const maxExtent=Math.max(...extent(cfg.box)),diag=norm(extent(cfg.box)),average=middle(cfg.physical);
const hud=$('hud'),stage=$('stage'),ctx=hud.getContext('2d',{willReadFrequently:true});
let width=0,height=0,dpr=1,mode=0,tool='',ready=false,currentView=0,pending=false,drag=null,noticeTimer,started=false;
const tick=()=>new Promise(resolve=>requestAnimationFrame(resolve));
const paths={
  panel:'M4 4H20Q22 4 22 6V18Q22 20 20 20H4Q2 20 2 18V6Q2 4 4 4ZM9 4V20',
  cube:'M12 2 21 7V17L12 22 3 17V7L12 2ZM3 7 12 12 21 7M12 12V22M7.5 4.5 16.5 9.5V19.5M3 12 12 17 21 12',
  cut:'M4 13V6L12 2 20 6V13M4 16V18L12 22 20 18V16M4 6 12 10 20 6M12 10V22M1 14 12 9 23 14 12 19ZM5 16 16 11',
  camera:'M3 6H7L9 3H15L17 6H21Q22 6 22 8V18Q22 20 20 20H4Q2 20 2 18V8Q2 6 3 6ZM16 13A4 4 0 1 1 8 13 4 4 0 1 1 16 13Z',
  expand:'M3 9V3H9M15 3H21V9M21 15V21H15M9 21H3V15',collapse:'M9 3V9H3M15 3V9H21M15 21V15H21M3 15H9V21',
  help:'M22 12A10 10 0 1 1 2 12 10 10 0 1 1 22 12ZM9 9A3 3 0 1 1 13 11.85Q12 12.3 12 14M12 17H12.01',
  eye:'M1.5 12Q5.5 4.7 12 4.7T22.5 12Q18.5 19.3 12 19.3T1.5 12ZM15.3 12A3.3 3.3 0 1 1 8.7 12 3.3 3.3 0 1 1 15.3 12Z',
  hide:'M2 2 22 22M8.5 5.2A13 13 0 0 1 12 4.7Q18.5 4.7 22.5 12A19 19 0 0 1 19.6 15.9M5 7Q3 8.7 1.5 12 5.5 19.3 12 19.3 15 19.3 17 18M9 9Q7 16 15 15',
  partial:'M1.5 12Q5.5 4.7 12 4.7T22.5 12Q18.5 19.3 12 19.3T1.5 12ZM9 12H15',
  fit:'M3 8V3H8M16 3H21V8M21 16V21H16M8 21H3V16M7 7H17V17H7Z',
  axis:'M5 4V18H21M5 18 13 10M2 7 5 4 8 7M18 15 21 18 18 21M10 10H13V13',
  frame:'M3 3H7M10 3H14M17 3H21V7M21 10V13M3 7V3M3 10V14M3 17V21H7M10 21H13M17.5 17.5 22 22M18.5 14A4.5 4.5 0 1 1 9.5 14 4.5 4.5 0 1 1 18.5 14ZM12 14H16M14 12V16',
  ruler:'M2 16 16 2 22 8 8 22ZM6 12 9 15M9 9 11 11M12 6 15 9M15 3 17 5',
  probe:'M20 12A8 8 0 1 1 4 12 8 8 0 1 1 20 12ZM12 1V6M12 18V23M1 12H6M18 12H23M14 12A2 2 0 1 1 10 12 2 2 0 1 1 14 12Z',
  plus:'M5 12H19M12 5V19',minus:'M5 12H19',close:'M5 5 19 19M5 19 19 5',
  reset:'M4 10A8.5 8.5 0 1 1 5 17M4 4V10H10',
  folder:'M3 5H9L11 7H21V10M3 5V19H20L23 10H6L3 19',
  mouse:'M5 9A7 7 0 0 1 19 9V15A7 7 0 0 1 5 15ZM12 2V10M5 10H19',
  move:'M12 2V22M2 12H22M9 5 12 2 15 5M9 19 12 22 15 19M5 9 2 12 5 15M19 9 22 12 19 15',
  zoom:'M16 16 22 22M18 10A8 8 0 1 1 2 10 8 8 0 1 1 18 10ZM6 10H14M10 6V14'
};
function icon(id){
  return '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[id]+'"/></svg>';
}
function elem(tag,cls,parent,txt){
  const e=document.createElement(tag); if(cls)e.className=cls;if(txt!=null)e.textContent=txt;if(parent)parent.append(e);return e;
}
function button(parent,name,action,cls=''){
  const e=elem('button',cls,parent,name); e.onclick=action; return e;
}
function press(el,yes){if(typeof el==='string')el=$(el);el.setAttribute('aria-pressed',String(!!yes))}
function busy(msg){
  $('busy').hidden=!msg;
  if(msg)$('busyText').textContent=msg;
}
function notice(txt,ms=3200){
  clearTimeout(noticeTimer);
  $('notice').textContent=txt;$('notice').hidden=!txt;
  if(txt&&ms)noticeTimer=setTimeout(()=>{$('notice').hidden=true},ms);
}
function problem(error){console.error(error);busy('');notice((error.message||error).toString(),0)}
function compressed(id){
  const tag=$(id);
  if(!tag)throw Error('缺少内嵌数据 '+id);
  const str=tag.textContent.trim();
  if(Uint8Array.fromBase64)return Uint8Array.fromBase64(str);
  const s=atob(str),out=new Uint8Array(s.length);
  for(let i=0;i<out.length;i++)out[i]=s.charCodeAt(i);
  return out;
}
async function inflate(id){
  if(!self.DecompressionStream)throw Error('请使用新版 Edge 或 Chrome 打开本地预览。');
  const stream=new Blob([compressed(id)]).stream().pipeThrough(new DecompressionStream('gzip'));
  const src=new Uint8Array(await new Response(stream).arrayBuffer());
  let i=0;
  return {
    read(n,w){
      const out=new Int32Array(n*w);
      for(let j=0;j<out.length;j++){
        let q=src[i++],u=q&127,shift=7;
        while(q>=128){
          if(shift>28)throw Error('预览数据异常');
          q=src[i++];u|=(q&127)<<shift;shift+=7;
        }
        out[j]=((u>>>1)^-(u&1))+(j>=w?out[j-w]:0);
      }
      if(i>src.length)throw Error('内嵌数据不完整');
      return out;
    },
    done(){if(i!==src.length)throw Error('预览数据校验失败')}
  };
}
function createWorker(id){
  const url=URL.createObjectURL(new Blob([$(id).textContent],{type:'text/javascript'}));
  const worker=new Worker(url);URL.revokeObjectURL(url);return worker;
}
function slide(id){
  const e=$(id);
  e.style.setProperty('--pct',100*(e.value-e.min)/(e.max-e.min)+'%');
  if($(id+'Out'))$(id+'Out').textContent=e.value+'%';
}
function widthFit(w,h,margin=1){
  return Math.min(width*.88/(w||1),height*.78/(h||1))*margin;
}
function schedule(){
  if(!pending){
    pending=true;requestAnimationFrame(()=>{pending=false;if(!width||!height)return;draw()});
  }
}
function closePanelOnSmall(){if(matchMedia('(max-width:930px)').matches)document.body.classList.add('noside')}
function scaleInfo(ppm){
  const max=Math.min(132,width*.19)/ppm,pow=Math.pow(10,Math.floor(Math.log10(max)));
  const n=([5,2,1].find(v=>v*pow<=max)||1)*pow;
  return {text:val(n,7)+' mm',len:n*ppm};
}
function displayScale(ppm,persp=false){
  const s=scaleInfo(ppm);
  $('scale').firstElementChild.textContent=(persp?'≈ ':'')+s.text;
  $('scale').lastElementChild.style.width=s.len+'px';
  $('scale').title=persp?'透视图标尺对应视图中心平面':'视图比例尺';
}
function gizmo(dirs,labs,colors){
  const lines=dirs.map(([x,y,z],i)=>({x:x*28,y:y*28,z,i})).sort((a,b)=>a.z-b.z);
  let svg='<svg viewBox="-44 -44 88 88" font-family="Segoe UI, sans-serif" font-size="11" font-weight="650" text-anchor="middle">';
  for(const p of lines){
    const d=Math.hypot(p.x,p.y);
    if(d<4)continue;
    const c=colors[p.i], r=1+9/d;
    svg+='<g fill="'+c+'"><path d="M0 0L'+p.x+' '+p.y+'" stroke="'+c+'" stroke-width="1.65"/><circle cx="'+p.x+'" cy="'+p.y+'" r="2.8"/><text x="'+(r*p.x)+'" y="'+(r*p.y+3.5)+'">'+labs[p.i]+'</text></g>';
  }
  $('axis').innerHTML=svg+'<circle r="3.5" fill="currentColor"/></svg>';
}

