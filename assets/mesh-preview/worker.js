'use strict';
// Local, read-only file slices. Block bounds come from this page's checked MSH.
const reader=new FileReaderSync();
function report(text,progress){self.postMessage({text,progress:Math.round(progress)})}
function calculate({file,meta,axis,at,nodes,faces}){
  const step=meta.stride,n=meta.points,eps=meta.eps;
  const side=new Uint8Array(n+1),dirty=new Uint8Array(meta.nb),tables=new Array(meta.nb);
  const nb=nodes,fb=faces;
  const groupSize=192;
  function read(offset,count,kind){
    const data=reader.readAsArrayBuffer(file.slice(offset,offset+24*count));
    if(data.byteLength!==24*count)throw Error('MSH 数据读取不完整');
    return new kind(data);
  }
  function overlaps(b,i){return b[6*i+axis]*.1<=at+eps&&b[6*i+axis+3]*.1>=at-eps}
  function blocks(offset,count,need,visit,kind,update){
    // Coalesce nearby page reads but keep the working window below 10 MiB.
    const length=Math.ceil(count/step);
    for(let i=0;i<length;){
      if(!need(i)){i++;continue}
      let end=i+1;
      for(let j=end;j<length&&j-i<groupSize&&j-end<=10;j++)if(need(j))end=j+1;
      const k=i*step,total=Math.min(end*step,count)-k;
      const batch=read(offset+24*k,total,kind);
      for(let t=i;t<end;t++)if(need(t))visit(t,batch,(t-i)*step,Math.min(step,count-t*step));
      i=end;update(i/length);
    }
  }
  report('定位相交节点',1);
  const candidates=new Uint8Array(meta.nb);
  for(let b=0;b<meta.nb;b++){
    if(overlaps(nb,b))candidates[b]=1;
    else if(nb[6*b+axis+3]*.1<at-eps)side.fill(1,b*step+1,Math.min(n,(b+1)*step)+1);
  }
  blocks(meta.start,n,b=>candidates[b],(b,a,j,m)=>{
    let offset=b*step+1;
    for(let k=0,t=j*3+axis;k<m;k++,t+=3)side[offset+k]=a[t]*1000-at< -eps?1:0;
  },Float64Array,f=>report('定位相交节点',2+22*f));
  const all=[],chunk=32768;
  let count=0,part,local=chunk*5,hits=0,base=0;
  report('筛选网格面',25);
  const counts=new Uint32Array(4);
  for(const [offset,nf,kind] of meta.zones){
    blocks(offset,nf,b=>overlaps(fb,b+base),(b,a,j,m)=>{
      for(let t=j*6,end=t+m*6;t<end;t+=6){
        const v=a[t],r=a[t+1],s=a[t+2],p=a[t+3],z=side[v]&1;
        if((side[r]&1)===z&&(side[s]&1)===z&&(side[p]&1)===z)continue;
        if(local===chunk*5){part=new Int32Array(chunk*5);all.push(part);local=0}
        part[local++]=kind;count++;counts[kind]++;
        if(count>16000000)throw Error('切面过大，请选择邻近位置');
        for(let i=0;i<4;i++){
          const id=a[t+i];
          if(id<1||id>n)throw Error('MSH 节点编号异常');
          if(!(side[id]&2)){side[id]|=2;dirty[Math.floor((id-1)/step)]=1;hits++}
          part[local++]=id;
        }
      }
    },Int32Array,f=>report('筛选网格面',25+40*(base+Math.ceil(nf/step)*f)/meta.fb));
    base+=Math.ceil(nf/step);
  }
  if(!count)throw Error('该位置没有截线，请将切面移动到流体域内。');
  const vertices=new Float64Array(hits*3);
  let next=0;
  const dimU=axis===0?1:0,dimV=axis===2?1:2;
  report('读取局部坐标',65);
  blocks(meta.start,n,b=>dirty[b],(b,a,j,m)=>{
    const table=tables[b]=new Uint32Array(m);
    for(let i=0,t=3*j;i<m;i++,t+=3){
      if(!(side[b*step+i+1]&2))continue;
      const d=a[t+axis]*1000-at;
      table[i]=next;
      vertices[next++]=Math.abs(d)<=eps?0:d;
      vertices[next++]=1000*a[t+dimU];vertices[next++]=1000*a[t+dimV];
    }
  },Float64Array,f=>report('读取局部坐标',65+22*f));
  report('计算截线',88);
  const output=Array.from(counts,n=>new Float64Array(n*4)),used=new Uint32Array(4);
  const ref=new Uint32Array(4),sd=new Float64Array(4),u=new Float64Array(4),v=new Float64Array(4);
  for(let h=0;h<count;h++){
    const a=all[Math.floor(h/chunk)],k=(h%chunk)*5,kind=a[k];
    for(let i=0;i<4;i++){
      const id=a[k+1+i]-1,b=Math.floor(id/step);
      ref[i]=tables[b][id-b*step];sd[i]=vertices[ref[i]];
    }
    let end=0;
    for(let i=0;i<4;i++){
      const j=(i+1)&3;if((sd[i]<0)===(sd[j]<0))continue;
      const f=sd[i]/(sd[i]-sd[j]),p=ref[i],q=ref[j];
      u[end]=vertices[p+1]+f*(vertices[q+1]-vertices[p+1]);
      v[end]=vertices[p+2]+f*(vertices[q+2]-vertices[p+2]);end++;
    }
    const start=end===4&&sd[0]*sd[2]<sd[1]*sd[3]?1:0;
    for(let i=start;i<end+start;i+=2){
      const j=i&3,r=(i+1)&3;
      if(Math.abs(u[j]-u[r])+Math.abs(v[j]-v[r])<eps)continue;
      let n=used[kind],out=output[kind];
      if(n+4>out.length){const a=new Float64Array(out.length+Math.max(16384,Math.ceil(out.length*.12)));a.set(out);output[kind]=out=a}
      out[n++]=u[j];out[n++]=v[j];out[n++]=u[r];out[n++]=v[r];used[kind]=n;
    }
    if(h%65536===0)report('计算截线',88+11*h/count);
  }
  if(!used[0])throw Error('切面不穿过内部网格，请选择流体域内的位置。');
  const result=output.map((xy,kind)=>({kind,xy:xy.subarray(0,used[kind])}));
  self.postMessage({result},output.map(t=>t.buffer));
}
self.onmessage=({data})=>{
  try{calculate(data)}
  catch(e){self.postMessage({error:e.name==='NotReadableError'?'无法读取本地文件，请重新选择对应 MSH。':String(e.message||e)})}
};

