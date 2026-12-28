'use strict';
// Depth-buffered software path for machines without a WebGL2 context.
const zones=new Map();
self.onmessage=({data})=>{
  if(data.key){zones.set(data.key,data);return}
  const {w,h,styles,cam,dpr,weight}=data,{o,u,r,n,q,k,sx,sy}=cam;
  const buf=new Uint8ClampedArray(w*h*4),depth=new Float32Array(w*h);depth.fill(-Infinity);
  for(const [key,tint] of styles){
    const {pos,idx}=zones.get(key),m=pos.length/3;
    const X=new Float32Array(m),Y=new Float32Array(m),Z=new Float32Array(m);
    for(let i=0,j=0;i<m;i++){
      const a=pos[j++]-o[0],b=pos[j++]-o[1],c=pos[j++]-o[2],z=n[0]*a+n[1]*b+n[2]*c,t=1/(1-z*q);
      X[i]=w*.5+dpr*(sx+k*t*(r[0]*a+r[1]*b+r[2]*c));
      Y[i]=h*.5+dpr*(sy-k*t*(u[0]*a+u[1]*b+u[2]*c));Z[i]=z*t;
    }
    function tri(a,b,c){
      const ax=X[a],ay=Y[a],bx=X[b],by=Y[b],cx=X[c],cy=Y[c];
      const left=Math.max(0,Math.ceil(Math.min(ax,bx,cx))),right=Math.min(w-1,Math.floor(Math.max(ax,bx,cx)));
      const top=Math.max(0,Math.ceil(Math.min(ay,by,cy))),bottom=Math.min(h-1,Math.floor(Math.max(ay,by,cy)));
      if(left>right||top>bottom)return;
      const e=bx-ax,f=by-ay,g=cx-ax,j=cy-ay,det=e*j-f*g;
      if(!det)return;
      const t=1/det,az=Z[a],d=Z[b]-az,l=Z[c]-az;
      const nx=(f*l-d*j)*k*dpr,ny=(e*l-g*d)*k*dpr,nz=det,inv=(nz>0?1:-1)/Math.sqrt(nx*nx+ny*ny+nz*nz);
      const s=.49+.36*Math.max(0,(-.38*nx+.64*ny+.72*nz)*inv)+.18*nz*inv;
      const pA=Math.abs(det)/Math.sqrt((e-g)*(e-g)+(f-j)*(f-j)+1e-12);
      const pC=Math.abs(det)/Math.sqrt(e*e+f*f+1e-12);
      const aa=Math.max(0,Math.min(1,(pA/dpr-1.7)*.28)),cc=Math.max(0,Math.min(1,(pC/dpr-1.7)*.28));
      const rr=s*tint[0]*255,gg=s*tint[1]*255,bb=s*tint[2]*255;
      for(let y=top;y<=bottom;y++)for(let x=left,id=y*w+x;x<=right;x++,id++){
        const u=((x-ax)*j-(y-ay)*g)*t,v=((y-ay)*e-(x-ax)*f)*t,m=1-u-v;
        if(u<-.000001||v<-.000001||m<-.000001)continue;
        const z=az+u*d+v*l;if(depth[id]>z)continue;depth[id]=z;
        const edge=weight*Math.max(aa*Math.min(1,Math.max(0,.5+.48*dpr-m*pA)),cc*Math.min(1,Math.max(0,.5+.48*dpr-v*pC)));
        const off=id*4;
        buf[off]=rr+(5-rr)*edge;buf[off+1]=gg+(18-gg)*edge;buf[off+2]=bb+(28-bb)*edge;buf[off+3]=255;
      }
    }
    for(let i=0;i<idx.length;i+=4){
      const a=idx[i],b=idx[i+1],c=idx[i+2],d=idx[i+3];
      if(Math.max(X[a],X[b],X[c],X[d])<0||Math.min(X[a],X[b],X[c],X[d])>=w||
         Math.max(Y[a],Y[b],Y[c],Y[d])<0||Math.min(Y[a],Y[b],Y[c],Y[d])>=h)continue;
      tri(a,b,c);tri(c,d,a);
    }
  }
  self.postMessage({pix:buf.buffer,w,h},[buf.buffer]);
};

