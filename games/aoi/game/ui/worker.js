'use strict';
const enc = new TextEncoder(), dec = new TextDecoder();
let ready;
async function init(language){
  const msg=(thai,english)=>language==='en'?english:thai;
  const release=await fetch('../../ai/web/release.json',{cache:'no-cache'});
  if(!release.ok) throw Error(msg('โหลดข้อมูลรุ่นเว็บไม่ได้','Could not load the game manifest.'));
  const meta=await release.json();
  let total=0;
  const parts=await Promise.all(meta.files.map(async name=>{
    const r=await fetch('../../ai/web/'+name);
    if(!r.ok)throw Error(msg('โหลดเอนจินไม่สำเร็จ (','Could not load the engine (')+r.status+')');
    const part=new Uint8Array(await r.arrayBuffer());
    total+=part.length;
    postMessage({progress:Math.floor(total*100/meta.bytes)});
    return part;
  }));
  if(total!==meta.bytes)throw Error(msg('ดาวน์โหลดไม่ครบ','The download was incomplete.'));
  const bytes=new Uint8Array(total);
  let offset=0;
  for(const part of parts){bytes.set(part,offset);offset+=part.length}
  const digest=await crypto.subtle.digest('SHA-256',bytes);
  if(Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('')!==meta.sha256)
    throw Error(msg('ข้อมูลเกมไม่ตรงกับรุ่นที่เลือก','The engine files are from a different release.'));
  const {instance}=await WebAssembly.instantiate(bytes,{});
  return instance.exports;
}
onmessage=async ({data:{id,language,url}})=>{
  try{
    const api=await (ready??=init(language));
    const bytes=enc.encode(url), ptr=api.alloc(bytes.length);
    new Uint8Array(api.memory.buffer,ptr,bytes.length).set(bytes);
    const p=api.request(ptr,bytes.length);
    const next=JSON.parse(dec.decode(new Uint8Array(api.memory.buffer,p,api.response_len())));
    postMessage({id,next});
  } catch(e){postMessage({id,next:{error:e.message}})}
};
