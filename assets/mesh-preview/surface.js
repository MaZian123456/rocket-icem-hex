const surface=(()=>{
  const canvas=$('solid'),fallback=$('cpu'),c2=fallback.getContext('2d');
  let gl=null,pg,uniform={},ebo,renderer,swBusy=false,swNext=null,swGeneration=0;
  const gpu=new Map(),raw=new Map(),loading=new Map(),rows=new Map(),fins=W3.filter(z=>z.group==='fin');
  const normalView={mode:'overview',label:'全部表面',dir:[-.61,-.82,.52]};
  const views=cfg.views.length?cfg.views:[normalView];
  const base=W3.some(z=>z.group!=='far')?W3.filter(z=>z.group!=='far'):W3;
  let visible=new Set(base.map(z=>z.key)),finID=clamp(3,1,Math.max(1,fins.length)),isolate='',last=null;
  let cam={o:average,r:[1,0,0],u:[0,0,1],n:[0,-1,0],sx:0,sy:0,k:1,q:0},sequence=0;
  const active=()=>W3.filter(z=>visible.has(z.key));
  const vert='#version 300 es\n'+
  'layout(location=0) in vec3 position;uniform vec3 origin,R,U,N;uniform vec2 factor,shift;uniform float perspective,depth;out vec2 grid;out vec3 point;'+
  'void main(){vec3 d=position-origin;point=vec3(dot(R,d),dot(U,d),dot(N,d));float w=1.-point.z*perspective;gl_Position=vec4(point.xy*factor+shift*w,-point.z*depth,w);int j=gl_VertexID&3;grid=vec2(j==1||j==2?1.:0.,j>=2?1.:0.);}';
  const frag='#version 300 es\n'+
  'precision highp float;in vec2 grid;in vec3 point;uniform vec3 tint;uniform float weight,pixel;out vec4 outColor;'+
  'void main(){vec3 n=normalize(cross(dFdx(point),dFdy(point)));if(n.z<0.)n=-n;'+
  'vec3 light=normalize(vec3(-.38,.64,.72));float facing=abs(n.z);float diff=.49+.36*max(0.,dot(n,light))+.18*facing;'+
  'vec3 base=tint*diff+vec3(.045,.06,.08)*pow(1.-facing,3.)+.075*pow(max(0.,dot(n,normalize(vec3(-.23,.32,1.)))),20.);'+
  'vec2 dx=dFdx(grid),dy=dFdy(grid);vec2 grad=sqrt(dx*dx+dy*dy)+vec2(1.e-8);vec2 cell=1./grad/pixel;vec2 dist=min(abs(grid),abs(1.-grid))/grad;'+
  'vec2 edge=(1.-smoothstep(vec2(max(.0,.46*pixel-.56)),vec2(.46*pixel+.56),dist))*smoothstep(vec2(1.6),vec2(5.4),cell);'+
  'float line=max(edge.x,edge.y)*weight;vec3 c=mix(base,vec3(.018,.071,.109),line);outColor=vec4(c,1.);}';
  function webgl(){
    const g=canvas.getContext('webgl2',{alpha:true,antialias:true,depth:true,stencil:false,premultipliedAlpha:false,preserveDrawingBuffer:true,powerPreference:'high-performance'});
    if(!g)return null;
    const compile=(kind,source)=>{
      const sh=g.createShader(kind);g.shaderSource(sh,source);g.compileShader(sh);
      if(!g.getShaderParameter(sh,g.COMPILE_STATUS))throw Error(g.getShaderInfoLog(sh));
      return sh;
    };
    pg=g.createProgram();g.attachShader(pg,compile(g.VERTEX_SHADER,vert));g.attachShader(pg,compile(g.FRAGMENT_SHADER,frag));g.linkProgram(pg);
    if(!g.getProgramParameter(pg,g.LINK_STATUS))throw Error(g.getProgramInfoLog(pg));
    g.useProgram(pg);
    for(const key of ['R','U','N','origin','factor','shift','depth','perspective','tint','pixel','weight'])uniform[key]=g.getUniformLocation(pg,key);
    const count=Math.max(...W3.map(z=>z.faces)),idx=new Uint32Array(count*6);
    for(let i=0,k=0;i<count;i++){
      let j=i*4;idx[k++]=j;idx[k++]=j+1;idx[k++]=j+2;idx[k++]=j;idx[k++]=j+2;idx[k++]=j+3;
    }
    ebo=g.createBuffer();g.bindBuffer(g.ELEMENT_ARRAY_BUFFER,ebo);g.bufferData(g.ELEMENT_ARRAY_BUFFER,idx,g.STATIC_DRAW);
    g.clearColor(0,0,0,0);g.enable(g.DEPTH_TEST);g.depthFunc(g.LEQUAL);g.disable(g.CULL_FACE);
    return g;
  }
  function fallbackOn(){
    gl=null;
    canvas.hidden=true;fallback.hidden=mode!==0;
    if(!renderer){
      renderer=createWorker('rasterWorker');
      renderer.onerror=e=>problem(Error('软件绘制失败。'+e.message));
      renderer.onmessage=e=>{
        swBusy=false;
        if(!swNext||!drag){
          const {pix,w,h}=e.data;
          if(w===fallback.width&&h===fallback.height)c2.putImageData(new ImageData(new Uint8ClampedArray(pix),w,h),0,0);
        }
        if(swNext){const frame=swNext;swNext=null;software(frame)}
      };
      for(const [key,data] of raw)renderer.postMessage({key,...data});
    }
    schedule();
  }
  function software(frame){
    if(swBusy){swNext=frame;return}
    swBusy=true;renderer.postMessage(frame);
  }
  function upload(z,data){
    if(!gl){renderer.postMessage({key:z.key,...data});return}
    const {pos,idx}=data,flat=new Float32Array(idx.length*3);
    for(let j=0,k=0;j<idx.length;j++){
      let i=idx[j]*3;flat[k++]=pos[i];flat[k++]=pos[i+1];flat[k++]=pos[i+2];
    }
    const vao=gl.createVertexArray();gl.bindVertexArray(vao);
    const posBuf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,posBuf);gl.bufferData(gl.ARRAY_BUFFER,flat,gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ebo);
    gpu.set(z.key,{vao,posBuf});
  }
  async function unpack(z){
    if(raw.has(z.key))return;
    if(loading.has(z.key))return loading.get(z.key);
    const request=(async()=>{
      let src=await inflate(z.key);
      const xyz=src.read(z.nodes,3),idx=src.read(z.faces,4);src.done();
      const pos=new Float64Array(xyz.length);
      for(let k=0;k<xyz.length;k++)pos[k]=xyz[k]/cfg.scale;
      for(let i=0;i<idx.length;i++)if(idx[i]<0||idx[i]>=z.nodes)throw Error('分区索引越界 '+z.name);
      const a={pos,idx};raw.set(z.key,a);upload(z,a);
    })();
    loading.set(z.key,request);
    try{await request}finally{loading.delete(z.key)}
  }
  async function ensure(){
    const required=active().filter(z=>!raw.has(z.key));
    if(!required.length)return;
    if(!mode)busy('正在读取表面网格');
    for(let i=0;i<required.length;i+=5)await Promise.all(required.slice(i,i+5).map(unpack));
  }
  function orient(n,up=[0,0,1],roll=0){
    n=unit(n);
    if(Math.abs(dot(n,up))>.997)up=[0,1,0];
    const r=unit(spin(unit(cross(up,n)),n,-roll*deg));
    cam.n=n;cam.r=r;cam.u=unit(cross(n,r));
  }
  function projectedFit(useSamples=true){
    const list=active();if(!list.length)return;
    let l=Infinity,r=-Infinity,d=Infinity,t=-Infinity;
    const R=cam.r,U=cam.u,N=cam.n,o=cam.o;
    function point(x,y,z){
      x-=o[0];y-=o[1];z-=o[2];
      const q=1/(1-cam.q*(N[0]*x+N[1]*y+N[2]*z));
      const a=(R[0]*x+R[1]*y+R[2]*z)*q,b=(U[0]*x+U[1]*y+U[2]*z)*q;
      l=Math.min(l,a);r=Math.max(r,a);d=Math.min(d,b);t=Math.max(t,b);
    }
    for(const z of list){
      const rawZone=raw.get(z.key);
      if(useSamples&&rawZone){
        const p=rawZone.pos,step=3*Math.max(1,Math.floor(p.length/35000));
        for(let i=0;i<p.length;i+=step)point(p[i],p[i+1],p[i+2]);
      }else for(const p of allCorners(z.box))point(...p);
    }
    cam.k=widthFit(r-l,t-d,1.025);
    cam.sx=-.5*(l+r)*cam.k;cam.sy=.5*(d+t)*cam.k;
  }
  function activeBounds(){
    const zones=active();if(!zones.length)return cfg.physical;
    return Array.from({length:6},(_,i)=>(i<3?Math.min:Math.max)(...zones.map(z=>z.box[i])));
  }
  function fit(){
    cam.o=middle(activeBounds());
    if(cam.q)cam.q=Math.min(cam.q,1.48/(norm(extent(activeBounds()))||1));
    projectedFit();schedule();
  }
  function frameView(v){
    if(!v)return;
    const b=activeBounds();
    cam.o=v.target||middle(b);cam.sx=cam.sy=0;
    orient(v.dir||normalView.dir,v.up,v.roll);
    cam.q=v.perspective?v.perspective/Math.max(1e-8,norm(extent(b))):0;
    if(v.size)cam.k=widthFit(v.size[0],v.size[1]);
    else projectedFit();
    schedule();
  }
  function finView(detail,n){
    const z=fins[n-1]||fins[0],a=z.center;
    const radial=unit([0,a[1],a[2]]),dir=unit(z.normal||[1,0,0]);
    const edge=unit(cross(dir,radial)),c=unit(cross(edge,dir)),w=norm(extent(z.box));
    const target=add(a,mul(c,.038*w));
    return {keys:[z.key],target,dir:unit(add(add(dir,mul(c,detail?.25:.175)),mul(edge,detail?-.32:-.255))),up:edge,
      size:detail?[.202*w,.145*w]:[.74*w,.475*w]};
  }
  async function activate(v,idx=-1,group=''){
    const ticket=++sequence;
    currentView=idx;isolate=group;last=v;
    visible=new Set(v.keys|| (v.groups?W3.filter(z=>v.groups.includes(z.group)):base).map(z=>z.key));
    if(v.keys&&v.keys.length===1&&fins.some(z=>z.key===v.keys[0]))isolate='fin';
    sync();
    if(!mode){buildPresets();setTool('');closePanelOnSmall()}
    await ensure();
    if(ticket!==sequence)return;
    frameView(v);if(!mode){busy('');schedule()}
  }
  function choose(i,keep=false){
    let v=views[i]||normalView;
    if((v.mode==='fin'||v.mode==='finDetail')&&fins.length){
      if(!keep&&isolate!=='fin')finID=clamp(v.index||finID,1,fins.length);
      v=finView(v.mode==='finDetail',finID);
    }
    return activate(v,i);
  }
  function solo(group){
    if(group==='fin'&&fins.length){
      return activate({groups:['fin'],dir:[-1,-.15,.07]},-1,'fin');
    }
    const dir={engine:[-1,-.19,.14],cap:[-1,0,0],cavity:[1,-.32,.19],legs:[-.51,-1,.42],body:[-.45,-1,.31]}[group]||normalView.dir;
    return activate({groups:[group],dir},-1,group);
  }
  function sync(){
    for(const [key,{row,eye,zones}] of rows){
      const n=zones.filter(z=>visible.has(z.key)).length;
      row.classList.toggle('off',!n);row.classList.toggle('only',n>0&&visible.size===n);
      eye.innerHTML=icon(!n?'hide':n<zones.length?'partial':'eye');press(eye,!!n);
      eye.title=(n?'隐藏':'显示')+zones[0].label;
    }
    [...$('finSelect').querySelectorAll('button')].forEach((b,i)=>press(b,visible.size===1&&visible.has(fins[i].key)));
    if(mode)return;
    const list=active(),count=list.reduce((sum,z)=>sum+z.faces,0);
    $('stat').textContent=num(count)+' 个四边形面已启用'+(!gl?' · 软件绘制':'');
    if(!count)notice('分区已全部隐藏，点左侧眼睛恢复显示');
  }
  async function toggle(group){
    const list=rows.get(group).zones,on=list.some(z=>visible.has(z.key)),hadFar=active().some(z=>z.group==='far');
    const ticket=++sequence;
    let wasEmpty=!visible.size;
    for(const z of list)if(on)visible.delete(z.key);else visible.add(z.key);
    isolate='';currentView=-1;sync();buildPresets();
    await ensure();if(ticket!==sequence)return;
    if(wasEmpty||hadFar!==(active().some(z=>z.group==='far'))){
      cam.q=0;fit();
    }
    if(!mode)busy('');schedule();
  }
  function zonesUI(){
    const order=['body','engine','fin','shaft','legs','rod','cavity','cap','far'];
    let keys=groups.slice().sort((a,b)=>(order.includes(a)?order.indexOf(a):7.5)-(order.includes(b)?order.indexOf(b):7.5));
    for(const key of keys){
      const zones=W3.filter(z=>z.group===key),z=zones[0],row=elem('div','zone',$('zones'));
      const eye=button(row,'',()=>toggle(key).catch(problem),'see');
      eye.setAttribute('aria-label','切换'+z.label);
      const name=button(row,'',()=>solo(key).catch(problem),'name');
      elem('i','dot',name).style.background=z.color;elem('span','',name,z.label);
      elem('small','',name,num(zones.reduce((s,t)=>s+t.faces,0)));
      name.title='单独查看 '+zones.map(z=>z.name).join(' · ');
      rows.set(key,{row,eye,zones});
    }
    $('finSelect').hidden=fins.length<2;
    fins.forEach((z,i)=>{
      const b=button($('finSelect').lastElementChild,''+(i+1),()=>{
        finID=i+1;
        const index=views.findIndex(v=>v.mode===(views[currentView]?.mode==='finDetail'?'finDetail':'fin'));
        (index>=0?choose(index,true):activate(finView(false,finID),-1,'fin')).catch(problem);
      });b.title=z.name;
    });
    $('walls').onclick=()=>choose(0).catch(problem);
    for(const [name,n] of [['沿 +X 看',[-1,0,0]],['沿 −X 看',[1,0,0]],['沿 +Y 看',[0,-1,0]],['沿 −Y 看',[0,1,0]],['沿 +Z 看',[0,0,-1]],['沿 −Z 看',[0,0,1]],['轴测图',[-1,-1,1]]]){
      button($('viewMenu'),name,()=>{$('viewMenu').hidden=true;cam.q=0;orient(n);fit()});
    }
  }
  function reset(){
    if(currentView>=0||isolate)frameView(last);
    else{orient(normalView.dir);cam.q=0;fit()}
  }
  function zoom(x,y,k){
    const f=clamp(cam.k*k,Math.min(width,height)/(5*diag),Math.max(width,height)*Math.min(5,cfg.scale/1000))/cam.k;
    cam.sx=(x-width/2)*(1-f)+cam.sx*f;cam.sy=(y-height/2)*(1-f)+cam.sy*f;
    cam.k*=f;schedule();
  }
  function pan(x,y){cam.sx+=x;cam.sy+=y;schedule()}
  function rotate(x,y){
    const a=-x*.006,b=y*.006;
    const r=spin(cam.r,cam.u,a),n=spin(spin(cam.n,cam.u,a),r,b);
    cam.n=unit(n);cam.u=unit(cross(n,r));cam.r=unit(r);schedule();
  }
  function center(x,y,factor=2,probe=false){
    // Rebase the orbit target at the frontmost quad under the pointer.
    const a=(x-width/2-cam.sx)/cam.k,b=-(y-height/2-cam.sy)/cam.k;
    const rr=add(cam.r,mul(cam.n,a*cam.q)),uu=add(cam.u,mul(cam.n,b*cam.q));
    const start=add(cam.o,add(mul(cam.r,a),mul(cam.u,b)));
    let best=-Infinity,hit=null;
    for(const z of active()){
      const src=raw.get(z.key);if(!src)continue;
      const {pos,idx}=src,n=pos.length/3,X=new Float64Array(n),Y=new Float64Array(n);
      for(let i=0,j=0;i<n;i++){
        let x=pos[j++]-start[0],y=pos[j++]-start[1],z=pos[j++]-start[2];
        X[i]=rr[0]*x+rr[1]*y+rr[2]*z;Y[i]=uu[0]*x+uu[1]*y+uu[2]*z;
      }
      const depth=i=>cam.n[0]*(pos[3*i]-cam.o[0])+cam.n[1]*(pos[3*i+1]-cam.o[1])+cam.n[2]*(pos[3*i+2]-cam.o[2]);
      for(let i=0;i<idx.length;i+=4){
        const p=idx[i],q=idx[i+1],r=idx[i+2],s=idx[i+3];
        if(Math.min(X[p],X[q],X[r],X[s])>0||Math.max(X[p],X[q],X[r],X[s])<0||Math.min(Y[p],Y[q],Y[r],Y[s])>0||Math.max(Y[p],Y[q],Y[r],Y[s])<0)continue;
        for(let j=0;j<2;j++){
          const v=j?r:q,w=j?s:r;
          const u0=X[v]*Y[w]-X[w]*Y[v],u1=X[w]*Y[p]-X[p]*Y[w],u2=X[p]*Y[v]-X[v]*Y[p];
          if(Math.min(u0,u1,u2)<0&&Math.max(u0,u1,u2)>0)continue;
          const det=u0+u1+u2;if(!det)continue;
          const value=(depth(p)*u0+depth(v)*u1+depth(w)*u2)/det;if(value>best){best=value;hit=z}
        }
      }
    }
    if(probe){
      if(!hit)return null;
      const p=add(cam.o,add(mul(cam.n,best),mul(sub(start,cam.o),1-best*cam.q)));
      return {p,zone:hit.name,span:Math.min(.55*Math.min(width,height)*(1-best*cam.q)/cam.k,diag*.14)};
    }
    if(!Number.isFinite(best))best=0;
    cam.o=add(cam.o,add(mul(cam.n,best),mul(sub(start,cam.o),1-best*cam.q)));
    cam.k/=Math.max(.05,1-best*cam.q);cam.q=0;cam.sx=cam.sy=0;zoom(width/2,height/2,factor);
  }
  function draw(){
    const list=active().filter(z=>raw.has(z.key));
    const weight=$('edges').checked?+$('strength').value/100:0;
    const styles=list.map(z=>[z.key,color($('colors').checked?z.color:'#b3c9db')]);
    if(gl){
      const g=gl;
      g.viewport(0,0,canvas.width,canvas.height);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);
      g.useProgram(pg);
      g.uniform3fv(uniform.origin,cam.o);g.uniform3fv(uniform.R,cam.r);g.uniform3fv(uniform.U,cam.u);g.uniform3fv(uniform.N,cam.n);
      g.uniform2f(uniform.factor,2*cam.k/width,2*cam.k/height);g.uniform2f(uniform.shift,2*cam.sx/width,-2*cam.sy/height);
      g.uniform1f(uniform.perspective,cam.q);g.uniform1f(uniform.weight,weight);g.uniform1f(uniform.pixel,dpr);
      const b=activeBounds(),corners=allCorners(b).map(p=>dot(sub(p,cam.o),cam.n));
      const zabs=Math.max(1e-9,...corners.map(Math.abs));
      g.uniform1f(uniform.depth,Math.max(.005,1-cam.q*Math.max(...corners))*.97/zabs);
      for(let i=0;i<list.length;i++){
        const z=list[i],entry=gpu.get(z.key);if(!entry)continue;
        g.uniform3fv(uniform.tint,styles[i][1]);g.bindVertexArray(entry.vao);
        g.drawElements(g.TRIANGLES,z.faces*6,g.UNSIGNED_INT,0);
      }
      g.bindVertexArray(null);
    }else if(renderer)software({w:fallback.width,h:fallback.height,cam:structuredClone(cam),dpr,styles,weight});
    stage.classList.toggle('detail',cam.k*norm(extent(activeBounds()))>width*3);
    displayScale(cam.k,!!cam.q);
    gizmo([0,1,2].map(i=>[cam.r[i],-cam.u[i],cam.n[i]]),labels,['#ff877c','#65e4b4','#74bcff']);
  }
  async function init(){
    try{gl=webgl()}catch(e){console.warn(e)}
    if(!gl)fallbackOn();
    canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();fallbackOn();sync();notice('已切换至软件绘制')});
    zonesUI();await choose(0);
  }
  return {views,init,pan,zoom,rotate,center,draw,fit,choose,reset,sync,
    get camera(){return cam},get canvas(){return gl?canvas:fallback},get isGL(){return !!gl},
    get title(){return (views[currentView]?.label||rows.get(isolate)?.zones[0].label||'自选分区')+(isolate==='fin'&&visible.size===1?' · '+finID+' 号舵':'')},
    get stable(){return !swBusy&&!swNext&&!loading.size},get count(){return raw.size},active,software:()=>renderer};
})();

