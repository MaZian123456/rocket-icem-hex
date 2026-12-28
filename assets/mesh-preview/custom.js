const customCuts=(()=>{
  let file=null,focus=null,axis=0,opened=false,job=null,run=0,launchOnPick=false,previous=null;
  const source=cfg.source,axes=Array.from($('normal').children);
  const show=(text,bad=false)=>{$('customStatus').textContent=text;$('customStatus').classList.toggle('error',bad)};
  function tab(on){
    opened=on;$('cutList').hidden=on;$('userCut').hidden=!on;press('instant',!on);press('custom',on);
    if(!on){
      if(job||!$('job').hidden)abort();
      if(section.index<0)section.choose(0).catch(problem);
    }else if(previous&&section.index>=0)section.custom(...previous);
  }
  function normal(i){
    focus=null;axis=i;axes.forEach((b,j)=>press(b,j===i));
    const lo=cfg.box[i],hi=cfg.box[i+3];
    $('limits').replaceChildren();elem('span','',$('limits'),val(lo));elem('span','',$('limits'),val(hi));
    $('offset').min=lo;$('offset').max=hi;
    $('offset').value=Number((cfg.physical[i]*.5+cfg.physical[i+3]*.5).toFixed(6));
    matchSlider();
  }
  function matchSlider(){
    const e=$('offset');
    $('offsetRange').value=((e.valueAsNumber-Number(e.min))/(Number(e.max)-Number(e.min)))*10000;
    slide('offsetRange');
  }
  async function validate(f){
    if(f.size!==source.bytes)return false;
    const buf=new Uint8Array(512*source.sample.length);
    for(let i=0;i<source.sample.length;i++){
      const n=source.sample[i];buf.set(new Uint8Array(await f.slice(n,n+512).arrayBuffer()),512*i);
    }
    if(!crypto.subtle)throw Error('请在新版 Edge 或 Chrome 中直接打开本地 HTML。');
    const hash=await crypto.subtle.digest('SHA-256',buf);
    return Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join('')===source.digest;
  }
  function lock(yes){
    for(const e of [...axes,$('offset'),$('offsetRange'),$('compute'),$('browse')])e.disabled=yes;
    $('job').hidden=!yes;
  }
  function stop(){
    if(job)job.terminate();job=null;lock(false);
  }
  function abort(){
    ++run;stop();show('已取消。当前画面保持不变。');
  }
  function pick(compute){
    launchOnPick=compute;$('picker').value='';$('picker').click();
  }
  async function load(){
    const f=$('picker').files[0];if(!f)return;
    file=null;$('sourceName').textContent=cfg.name;show('正在核对 MSH 分区和坐标样本…');
    $('compute').disabled=true;
    try{
      if(!await validate(f)){show('文件与本页网格不匹配。请选择 '+cfg.name+'。',true);return}
      file=f;$('sourceName').textContent='已匹配  '+f.name;show('');
      if(launchOnPick)await calculate();
    }catch(e){show(e.message,true)}
    finally{if(!job)$('compute').disabled=false}
  }
  async function calculate(){
    const e=$('offset'),at=e.valueAsNumber;
    if(!Number.isFinite(at)||at<=Number(e.min)||at>=Number(e.max)){show('请输入范围内的坐标，切面须位于外边界以内。',true);e.focus();return}
    if(!file){pick(true);return}
    const token=++run,i=axis,placement=focus;
    lock(true);show('');$('progressText').textContent='准备空间索引';$('progress').value=0;
    try{
      const decoded=await inflate('groupsIndex');if(token!==run)return;
      const nodes=decoded.read(source.nb,6),faces=decoded.read(source.fb,6);decoded.done();
      const worker=job=createWorker('customWorker');
      worker.onmessage=({data})=>{
        if(token!==run)return;
        if(data.error){stop();show(data.error,true);return}
        if(data.result){
          stop();
          const spec={key:'custom-'+token,axis:labels[i],at,label:'自定切面',
            basis:[[0,1,0,0,0,1,1,0,0],[1,0,0,0,0,1,0,1,0],[1,0,0,0,1,0,0,0,1]][i].concat(at)};
          try{
            if(placement){
              const {p,span}=placement;
              const a=p[i===0?1:0],b=p[i===2?1:2];
              spec.spots=[['选中点附近',a,b,span*1.35,span]];
            }
            section.custom(spec,data.result);previous=[spec,data.result];show(labels[i]+' = '+val(at,6)+' mm，已完成。');
          }catch(e){show(e.message,true)}
          return;
        }
        $('progress').value=data.progress;$('progressText').textContent=data.text+'  '+data.progress+'%';
      };
      worker.onerror=e=>{stop();show('切面计算未完成。'+e.message,true)};
      worker.postMessage({file,meta:source,axis:i,at,nodes,faces},[nodes.buffer,faces.buffer]);
    }catch(e){stop();show(e.message,true)}
  }
  function pickPoint(hit){
    if(!hit){notice('没有选中表面，请点击网格上的点。');return}
    setTool('');notice('');
    const dlg=$('probeDialog'),area=$('probeOptions');
    $('probeMessage').textContent='已选中 '+hit.zone+'，请选择切面法向。';
    $('probeHint').textContent=file?'将从已匹配的 MSH 读取局部网格。':'继续时请指定本机的 '+cfg.name+'。';
    area.replaceChildren();
    for(let i=0;i<3;i++){
      const at=Number(hit.p[i].toFixed(6));
      const buttonEl=button(area,labels[i]+' = '+val(at,6)+' mm',()=>{
        dlg.close();if(job||!$('job').hidden)abort();
        switchMode(1).catch(problem);
        tab(true);normal(i);focus=hit;
        $('offset').value=at;matchSlider();calculate();
      });
      elem('span','',buttonEl,['YZ','XZ','XY'][i]+' 切面');
      buttonEl.disabled=at<=cfg.box[i]||at>=cfg.box[i+3];
    }
    dlg.showModal();
  }
  function init(){
    $('cancelProbe').onclick=()=>$('probeDialog').close();
    $('custom').onclick=()=>tab(true);$('instant').onclick=()=>tab(false);
    $('offset').oninput=()=>{focus=null;matchSlider();show('点击“生成切面”应用新坐标。')};
    $('offset').onkeydown=e=>{if(e.key==='Enter')calculate()};
    $('offsetRange').oninput=()=>{focus=null;show('点击“生成切面”应用新坐标。');
      const e=$('offset');
      e.value=Number((Number(e.min)+(Number(e.max)-Number(e.min))*Number($('offsetRange').value)/10000).toFixed(6));
      slide('offsetRange');
    };
    axes.forEach((b,i)=>b.onclick=()=>{normal(i);show('点击“生成切面”应用新坐标。')});normal(0);
    $('compute').onclick=calculate;$('browse').onclick=()=>pick(false);$('picker').onchange=load;$('abort').onclick=abort;
    $('sourceName').textContent=cfg.name;
  }
  return {init,pickPoint,validate,get running(){return !!job},get selected(){return file?.name},get open(){return opened}};
})();

