const section=(()=>{
  const canvas=$('slice'),g=canvas.getContext('2d'),cutButtons=[],cache=new Map();
  const palette=[['#98d4f7','#ffbb5e','#57d8be','#f08693'],['#245977','#b75808','#047f6b','#b33f61']];
  const descriptions=['内部网格','壁面','远场','其他边界'];
  const block=128;
  let current=null,selected=null,index=-1,position=0,seq=0;
  let cam={x:0,y:0,k:1},image=null,buffer=null,samples=null,stamp='',marks=[],crosshair=null;
  const paper=()=>$('light').checked?1:0;
  const toScreen=(u,v)=>[width*.5+(u-cam.x)*cam.k,height*.5-(v-cam.y)*cam.k];
  const toModel=(x,y)=>[cam.x+(x-width*.5)/cam.k,cam.y-(y-height*.5)/cam.k];
  const centerX=()=>cam.x-width/(2*cam.k),centerY=()=>cam.y+height/(2*cam.k);
  function bounds2(b){
    if(b[2]<b[0])return null;
    return [(b[0]+b[2])*.5,(b[1]+b[3])*.5,Math.max(1e-6,b[2]-b[0]),Math.max(1e-6,b[3]-b[1])];
  }
  function planeText(z,short=false){
    return typeof z.axis==='number'?(short?'θ ':'绕 X 轴  ')+z.axis+'°'+(z.at?'  Δ '+val(z.at):''):z.axis+(short?'  ':' = ')+val(z.at,6)+(short?'':' mm');
  }
  function layer(kind,xy){
    const count=xy.length>>2,boxes=new Float64Array(Math.ceil(count/block)*4),b=[Infinity,Infinity,-Infinity,-Infinity];
    for(let j=0,t=0;j<count;j+=block,t+=4){
      let l=Infinity,r=-Infinity,d=Infinity,u=-Infinity;
      const end=Math.min(count,j+block)*4;
      for(let i=j*4;i<end;i+=2){
        const x=xy[i],y=xy[i+1];l=Math.min(l,x);r=Math.max(r,x);d=Math.min(d,y);u=Math.max(u,y);
      }
      boxes[t]=l;boxes[t+1]=d;boxes[t+2]=r;boxes[t+3]=u;
      b[0]=Math.min(b[0],l);b[1]=Math.min(b[1],d);b[2]=Math.max(b[2],r);b[3]=Math.max(b[3],u);
    }
    return {kind,xy,boxes,b};
  }
  function finish(s,layers){
    const range=[Infinity,Infinity,-Infinity,-Infinity],walls=range.slice();
    let total=0;
    for(const l of layers){
      total+=l.xy.length/4;
      for(let k=0;k<4;k++){
        const op=k<2?Math.min:Math.max;
        range[k]=op(range[k],l.b[k]);if(l.kind===1||l.kind===3)walls[k]=op(walls[k],l.b[k]);
      }
    }
    const full=bounds2(range),wall=bounds2(walls);
    if(!full)throw Error('切面未与体网格相交，请调整位置。');
    const spots=s.spots?.length?s.spots.map(a=>a.slice()):[];
    if(wall&&wall[2]>1e-5&&wall[3]>1e-5&&!spots.length)spots.push(['物面附近',wall[0],wall[1],wall[2]*1.22,wall[3]*1.22]);
    spots.push(['全域',...full]);
    const isRadial=typeof s.axis==='number',axes=isRadial?['X','R']:s.axis==='X'?['Y','Z']:s.axis==='Y'?['X','Z']:['X','Y'];
    return {s,layers,spots,axes,total};
  }
  async function decode(s){
    if(cache.has(s.key))return cache.get(s.key);
    const binary=await inflate(s.key),layers=[];
    for(const [kind,nv,ne] of s.layers){
      const p=binary.read(nv,2),e=binary.read(ne,2),xy=new Float64Array(ne*4);
      for(let i=0,j=0;i<e.length;i++){
        let a=2*e[i];if(a<0||a>=p.length)throw Error('切面端点索引越界');
        xy[j++]=p[a]/cfg.scale;xy[j++]=p[a+1]/cfg.scale;
      }
      layers.push(layer(kind,xy));
    }
    binary.done();const res=finish(s,layers);
    if(cache.size>=3)cache.delete(cache.keys().next().value);
    cache.set(s.key,res);return res;
  }
  function fit(i){
    if(!current)return;
    position=i;const p=current.spots[i];
    cam={x:p[1],y:p[2],k:widthFit(p[3],p[4],1.04)};
    marks=[];crosshair=null;
    if(mode){setTool('');buildPresets();schedule()}
  }
  function legend(){
    const area=$('legend');area.replaceChildren();
    if(!current)return;
    for(const {kind} of current.layers){
      const item=elem('span','',area);const i=elem('i','',item);i.style.background=palette[paper()][kind];item.append(descriptions[kind]);
    }
  }
  function sync(){
    if(!mode||!current)return;
    cutButtons.forEach((button,i)=>press(button,i===index));
    $('stat').textContent=num(current.total)+' 条截线';
    $('cutTitle').textContent=planeText(current.s)+'  ·  '+current.axes.join(' – ');
    $('cutTitle').title=typeof current.s.axis==='number'?'R = Y cos θ + Z sin θ，θ 从 +Y 转向 +Z':'全局坐标，单位 mm';
    legend();buildPresets();
  }
  function set(res,idx){
    current=res;index=idx;stamp='';marks=[];crosshair=null;
    if(mode){busy('');closePanelOnSmall();sync()}fit(0);
  }
  async function choose(i){
    const ticket=++seq;
    selected=i;
    if(mode)busy('正在载入切面');
    const data=await decode(cfg.cuts[i]);
    if(ticket===seq)set(data,i);
  }
  function custom(s,items){
    ++seq;selected=null;set(finish(s,items.filter(m=>m.xy.length).map(m=>layer(m.kind,m.xy))),-1);
  }
  function zoom(x,y,f){
    if(!current)return;
    const [a,b]=toModel(x,y);
    cam.k=clamp(f*cam.k,Math.min(width,height)/(diag*4),Math.max(width,height)*cfg.scale/50);
    const [u,v]=toModel(x,y);cam.x+=a-u;cam.y+=b-v;schedule();
  }
  function pan(x,y){cam.x-=x/cam.k;cam.y+=y/cam.k;schedule()}
  function center(x,y,f=2){const [a,b]=toModel(x,y);cam.x=a;cam.y=b;zoom(width/2,height/2,f)}
  // Antialias by maximum coverage. Dense, unresolved stripes cannot saturate the whole field.
  function interior(l){
    const {xy,boxes}=l,W=canvas.width,H=canvas.height,scale=cam.k*dpr;
    const xmin=centerX(),ymax=centerY(),xmax=xmin+W/scale,ymin=ymax-H/scale;
    if(!image||W!==image.width||H!==image.height){
      image=g.createImageData(W,H);buffer=new Uint8Array(W*H);
    }
    buffer.fill(0);
    const radius=.52+.43*dpr;
    const mark=(k,v)=>{if(v>buffer[k])buffer[k]=Math.min(255,v)};
    for(let t=0;t<boxes.length;t+=4){
      if(boxes[t]>xmax||boxes[t+2]<xmin||boxes[t+1]>ymax||boxes[t+3]<ymin)continue;
      const end=Math.min(xy.length,(t+4)*block);
      for(let j=t*block;j<end;j+=4){
        let x=(xy[j]-xmin)*scale,y=(ymax-xy[j+1])*scale,u=(xy[j+2]-xmin)*scale,v=(ymax-xy[j+3])*scale;
        if(Math.min(x,u)>W||Math.max(x,u)<-1||Math.min(y,v)>H||Math.max(y,v)<-1)continue;
        const dx=Math.abs(u-x),dy=Math.abs(v-y),len=Math.max(dx,dy);
        if(len<.01)continue;
        const intensity=255*(.225+.775*Math.min(1,len/(6*dpr)));
        if(dx>dy){
          if(x>u){let k=x;x=u;u=k;k=y;y=v;v=k}
          const slope=(v-y)/(u-x),t0=Math.max(0,Math.ceil(x-.45)),t1=Math.min(W-1,Math.floor(u+.45));
          const rad=radius*Math.sqrt(1+slope*slope);
          for(let i=t0;i<=t1;i++){
            const p=y+(i-x)*slope,lo=Math.max(0,Math.ceil(p-rad)),hi=Math.min(H-1,Math.floor(p+rad));
            for(let b=lo;b<=hi;b++)mark(b*W+i,(rad-Math.abs(p-b))*intensity);
          }
        }else{
          if(y>v){let k=x;x=u;u=k;k=y;y=v;v=k}
          const slope=(u-x)/(v-y),t0=Math.max(0,Math.ceil(y-.45)),t1=Math.min(H-1,Math.floor(v+.45));
          const rad=radius*Math.sqrt(1+slope*slope);
          for(let i=t0;i<=t1;i++){
            const p=x+(i-y)*slope,lo=Math.max(0,Math.ceil(p-rad)),hi=Math.min(W-1,Math.floor(p+rad));
            for(let b=lo;b<=hi;b++)mark(i*W+b,(rad-Math.abs(p-b))*intensity);
          }
        }
      }
    }
    const tint=color(palette[paper()][0]).map(v=>Math.round(v*255)),a=+$('weight').value/100,p=image.data;
    // Fade overfull pixels only. Use the 7 px neighbourhood to distinguish subpixel stacks from single long wires.
    const reach=Math.max(3,Math.round(3*dpr)),den=1/(255*(2*reach+1)**2);
    if(!samples||samples.length!==buffer.length)samples=new Uint16Array(buffer.length);
    const vert=new Int32Array(W);
    for(let y=0;y<H;y++){
      const start=y*W;let sum=0;
      for(let x=0;x<reach;x++)sum+=buffer[start+x];
      for(let x=0;x<W;x++){
        if(x+reach<W)sum+=buffer[start+x+reach];
        if(x>reach)sum-=buffer[start+x-reach-1];
        samples[start+x]=sum;
      }
    }
    for(let i=0;i<reach*W;i++)vert[i%W]+=samples[i];
    for(let y=0,i=0;y<H;y++)for(let x=0;x<W;x++,i++){
      if(y+reach<H)vert[x]+=samples[i+reach*W];
      if(y>reach)vert[x]-=samples[i-(reach+1)*W];
      const c=vert[x]*den,weight=Math.min(1,Math.max(0,(c-.19)*2.45));
      const smooth=weight*weight*(3-2*weight),v=buffer[i];
      const j=i*4;
      p[j]=tint[0];p[j+1]=tint[1];p[j+2]=tint[2];p[j+3]=(v*(1-.92*smooth)+smooth*49)*a;
    }
    g.putImageData(image,0,0);
  }
  function outline(l){
    const {xy,kind}=l,tint=palette[paper()][kind],k=cam.k,x0=centerX(),y0=centerY();
    g.beginPath();g.lineCap='round';g.strokeStyle=tint;g.lineWidth=kind===1?1.9:1.5;
    for(let i=0;i<xy.length;i+=4){
      const x=(xy[i]-x0)*k,y=(y0-xy[i+1])*k,u=(xy[i+2]-x0)*k,v=(y0-xy[i+3])*k;
      if(Math.min(x,u)>width+1||Math.max(x,u)<-1||Math.min(y,v)>height+1||Math.max(y,v)<-1)continue;
      g.moveTo(x,y);g.lineTo(u,v);
    }
    g.stroke();
  }
  function draw(){
    if(!current)return;
    const change=[current.s.key,index,cam.x,cam.y,cam.k,canvas.width,canvas.height,$('weight').value,paper()].join(' ');
    if(stamp!==change){
      stamp=change;g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,width,height);
      for(const l of current.layers)if(!l.kind)interior(l);
      for(const l of current.layers)if(l.kind)outline(l);
      displayScale(cam.k);
      const ink=paper()?['#b05838','#007867']:['#fc9e73','#64daba'];
      gizmo([[1,0,0],[0,-1,0]],current.axes,ink);
    }
    overlay();
  }
  function locate(x,y,doSnap){
    const p=toModel(x,y),a=p[0],b=p[1];
    if(!doSnap||!$('snap').checked||!current)return {p,snap:false};
    let dist=11/cam.k,min=dist*dist,c=null;
    for(const {xy,boxes} of current.layers){
      for(let t=0;t<boxes.length;t+=4){
        if(boxes[t]>a+dist||boxes[t+1]>b+dist||boxes[t+2]<a-dist||boxes[t+3]<b-dist)continue;
        const end=Math.min(xy.length,(t+4)*block);
        for(let i=t*block;i<end;i+=2){
          const u=xy[i]-a,v=xy[i+1]-b,d=u*u+v*v;
          if(d<min){min=d;c=[xy[i],xy[i+1]]}
        }
      }
    }
    return {p:c||p,snap:!!c};
  }
  function hover(x,y){
    if(!current||!mode)return;
    const m=locate(x,y,tool==='ruler');
    const b=current.s.basis;
    $('cursor').hidden=false;
    $('cursor').textContent=labels.map((a,i)=>a+' '+val(b[i]*m.p[0]+b[i+3]*m.p[1]+b[i+6]*b[9],4)).join('   ');
    if(tool==='ruler'){crosshair=m;schedule()}
  }
  function mark(x,y){
    if(!current)return;
    if(marks.length>=2)marks=[];
    const m=locate(x,y,true);marks.push(m.p);crosshair=null;schedule();
  }
  function overlay(){
    ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,width,height);
    const c=paper()?'#9a2161':'#ffe593',p=marks.map(m=>toScreen(...m));let end=marks[1];
    if(crosshair&&tool==='ruler'){
      const [x,y]=toScreen(...crosshair.p);
      ctx.lineWidth=1;ctx.strokeStyle=c;
      ctx.beginPath();ctx.moveTo(x-9,y);ctx.lineTo(x+9,y);ctx.moveTo(x,y-9);ctx.lineTo(x,y+9);
      if(crosshair.snap){ctx.moveTo(x+6,y);ctx.arc(x,y,6,0,Math.PI*2)}ctx.stroke();
      if(p.length===1){p.push([x,y]);end=crosshair.p}
    }
    if(p.length===2){
      const [[a,b],[u,v]]=p;
      ctx.beginPath();ctx.moveTo(a,b);ctx.lineTo(u,v);ctx.lineWidth=1.7;ctx.strokeStyle=c;ctx.stroke();
      const text=val(norm(sub(marks[0],end)),5)+' mm';
      ctx.font='600 14px Segoe UI, sans-serif';const n=ctx.measureText(text).width+22;
      const x=clamp((a+u-n)/2,4,width-n-4),y=clamp((b+v)/2-40,4,height-32);
      ctx.fillStyle=paper()?'#8c2457':'#ffe294';ctx.beginPath();ctx.roundRect(x,y,n,28,6);ctx.fill();
      ctx.fillStyle=paper()?'#fff':'#322510';ctx.fillText(text,x+11,y+19);
    }
    for(const [x,y] of p){
      ctx.beginPath();ctx.arc(x,y,4.3,0,Math.PI*2);ctx.fillStyle=c;ctx.fill();ctx.lineWidth=1.3;ctx.strokeStyle='#182e42';ctx.stroke();
    }
  }
  function clear(){marks=[];crosshair=null;schedule()}
  function init(){
    cfg.cuts.forEach((s,i)=>{
      const b=button($('cutList'),'',()=>choose(i).catch(problem),'cutOpt');
      elem('b','',b,s.label);elem('span','',b,planeText(s,true));b.title=s.label+' · '+planeText(s);
      cutButtons.push(b);
    });
    $('light').onchange=()=>{stage.classList.toggle('paper',mode&&paper());legend();schedule()};
  }
  return {init,choose,custom,decode,sync,draw,zoom,center,pan,fit,mark,hover,clear,legend,
    leave(){crosshair=null;$('cursor').hidden=true;schedule()},
    get ready(){return !!current},get data(){return current},get title(){return current?current.s.label+'  '+planeText(current.s):''},
    get canvas(){return canvas},get camera(){return cam},get index(){return index},get position(){return position},
    get marks(){return marks},get selected(){return selected}};
})();

