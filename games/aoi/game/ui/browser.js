'use strict';
const web = !(location.hostname==='127.0.0.1' && (location.port==='8879' || new URLSearchParams(location.search).has('native')));
const webSims={'0.25':2,'1':8,'3':24,'5':64};
const webSpeeds={'0.25':'เร็ว','1':'ปกติ','3':'ละเอียด','5':'ลึก'};
let machine,sequence=0;
const pending=new Map();
function requestWeb(path,params){
  if(!machine){
    machine=new Worker('worker.js?v=22c126590f9f');
    machine.onmessage=({data:{id,next,progress}})=>{
      if(progress!=null){document.getElementById("ask").textContent="กำลังโหลดเกมและ AI · "+progress+"%";return}
      const callback=pending.get(id);
      if(!callback)return;
      pending.delete(id);
      if(next.error)callback.reject(Error(next.error));
      else callback.resolve(next);
    };
    machine.onerror=()=>{
      for(const cb of pending.values())cb.reject(Error('เริ่มระบบเกมไม่ได้ โปรดลองโหลดหน้าใหม่'));
      pending.clear();machine.terminate();machine=null;
    };
  }
  if(path==='ai')params={sims:webSims[params.seconds]||8};
  return new Promise((resolve,reject)=>{
    const id=++sequence;
    pending.set(id,{resolve,reject});
    machine.postMessage({id,url:'/api/'+path+'?'+new URLSearchParams(params)});
  });
}
