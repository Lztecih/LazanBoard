'use strict';
// Seat ownership is enforced in this controller. A user decision is never sent to the AI.
const QUICK={players:4,draft:3,expansion:0,seed:202};
const OPENING=[1669,1679,1682,1673,1684,1671,1677,1655,1686,1663,1652,1642,1665,1662,1646,1675,1616,3,97,41,21,16,95,63,28,166,1631,1618];
const KEY='lazanboard.aoi.saved.v1', D=$('#dialog'), body=$('#body');
let prefs,version={},timer,paused=false,writable=true,saveOK=true;
const isMine=()=>V && V.who>=0 && human.has(V.who);
const available=name=>!!(isMine() && !busy && V.legal.some(a=>a.name===name));
const quote=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;');
const join=(a,f)=>a.map(f).join('');
const nameOf=q=>human.has(q)?'คุณ':'AI '+(q+1);
const actor=q=>nameOf(q)+(V.state.players[q]?.faction?' · '+cap(V.state.players[q].faction):'');
function message(s){$('#status').textContent=s||'';$('#status').hidden=!s}
function modal(title,html,style=''){
  $('#dtitle').textContent=title; body.innerHTML=html;
  D.className=style;
  if(!D.open)D.showModal();
  body.scrollTop=0;
}
D.onclick=e=>{if(e.target===D && !D.matches(':hover'))D.close()};
$('#close').onclick=()=>D.close();
D.onclose=()=>{board.focus();schedule()};
async function call(path,params={}){
  if(web)return requestWeb(path,params);
  const res=await fetch('/api/'+path+'?'+new URLSearchParams(params),{cache:'no-store',headers:{'X-Boardroom':'1'}});
  const next=await res.json();
  if(!res.ok||next.error)throw Error(next.error||res.statusText);
  return next;
}
function save(){
  try{localStorage.setItem(KEY,JSON.stringify({...prefs,ids:V.ids}));}
  catch(e){saveOK=false;message('บันทึกในเบราว์เซอร์ไม่ได้ กรุณาเปิดพื้นที่จัดเก็บในเครื่อง')}
}
function schedule(){
  clearTimeout(timer);
  if(busy||paused||D.open||!V||V.who<0||isMine())return;
  const expected=V;
  timer=setTimeout(()=>{if(expected===V&&!D.open&&!isMine()&&!busy&&!paused)move('ai',{seconds:prefs.seconds})},400);
}
function undoCount(){
  if(!V)return 0;
  for(let i=V.log.length-1;i>=prefs.floor;i--)if(human.has(V.log[i][0]))return V.log.length-i;
  return 0;
}
async function move(path,q,config){
  if(!writable||busy)return;
  if(path==='ai'&&(!V||V.who<0||isMine()))return;
  if(path==='act'&&(!isMine()||!V.legal.some(a=>a.id===q.id)))return;
  clearTimeout(timer);busy=true;paused=false;message('');
  if(D.open)D.close();
  document.body.classList.add('busy');$('#undo').disabled=true;
  let success=false;
  try{
    const next=await call(path,q);
    if(config){prefs=config;human=new Set([config.seat])}
    V=next;save();success=true;
  }catch(e){
    paused=true;
    message('ดำเนินการไม่สำเร็จ · '+e.message+' · โหลดหน้าอีกครั้งเพื่อลองใหม่');
    if(!V){$('#ask').textContent='เปิดโต๊ะไม่สำเร็จ';$('#controls').innerHTML='<button onclick="location.reload()">ลองใหม่</button>'}
  }finally{busy=false;document.body.classList.remove('busy')}
  if(V){
    if(config)window.scrollTo(0,0);
    draw();
    if(V.who<0 && success)results();
    else schedule();
  }
}
function startGame(options,seat,seconds,opening=[]){
  const config={options,seat,seconds,floor:opening.length};
  return move(opening.length?'restore':'new',opening.length?{...options,moves:opening.join(',')}:options,config);
}
async function launch(){
  try{
    version=await call('version');
    let saved;
    try{saved=JSON.parse(localStorage.getItem(KEY))}catch(e){saveOK=false}
    if(saved?.options && Array.isArray(saved.ids) && Number.isInteger(saved.seat) && saved.seat>=0 && saved.seat<saved.options.players){
      const {ids,...settings}=saved;
      await move('restore',{...settings.options,moves:ids.join(',')},settings);
    }else await startGame(QUICK,0,1,OPENING);
  }catch(e){
    console.error(e);
    message('เปิดโต๊ะไม่ได้ · '+e.message);$('#ask').textContent='กรุณาโหลดหน้าอีกครั้ง';
  }
}
function playerDetails(q){
  players();
  modal(actor(q),$('#players').children[q].outerHTML);
}
function explain(title,content){modal(title,`<div class="card">${content}</div>`)}
function results(){
  let rows=V.state.players.map((p,q)=>({q,v:p.vp})).sort((a,b)=>b.v-a.v);
  modal('คะแนนจบเกม',`<div class="standings">${join(rows,({q,v})=>`<section><div>${dot(q)} ${actor(q)} <b>${v} VP</b></div><small>พื้นที่ ${V.final_parts[q][0]} · วิชา ${V.final_parts[q][1]} · ทรัพยากรสุทธิ ${V.final_parts[q][2]}</small></section>`)}</div><button class="primary" onclick="newTable()">เริ่มเกมใหม่</button>`);
}
function chooseByName(name){
  if(available(name))pick(V.legal.filter(a=>a.name===name));
}
function go(path,q){if(path==='act' && isMine())pick(V.legal.filter(a=>a.id===+q.id))}
function pick(list){
  if(!isMine()||busy||!list.length)return;
  if(list.length>1){options('เลือกแอ็กชันที่ช่อง '+displayHex(hexOf(list[0].name)),list);return}
  const a=list[0],same=V;
  if(!V.legal.includes(a))return;
  board.focus(a.name);
  modal('ยืนยันการเล่น',`<div class="summary">${say(a)}</div>
  <div class="row end"><button class="back">กลับไปเลือก</button><button class="primary" id="confirm">ยืนยัน</button></div>`,'confirm');
  $('.back').onclick=()=>D.close();
  $('#confirm').onclick=()=>{if(same===V)move('act',{id:a.id})};
}
const groupOf=n=>/^pass/.test(n)?'ผ่าน':/^convert/.test(n)?'แลกทรัพยากร':/^(power|book) /.test(n)?'Power & Books':/^scholar /.test(n)?'ส่ง Scholar':hexOf(n)||/^bridge /.test(n)?'กระดาน':/^faction /.test(n)?'เผ่า':/^display /.test(n)?'ภูมิประเทศ':/^palace tile /.test(n)?'Palace':/^bonus /.test(n)?'โบนัส':'แอ็กชัน';
function optionTags(list){
  return join(list,a=>`<button data-choice="${a.id}">${say(a)}</button>`);
}
function options(title,list){
  if(!isMine()||busy||!list.length)return;
  const groups={};
  for(const a of list)(groups[groupOf(a.name)]??=[]).push(a);
  modal(title,join(Object.entries(groups),([title,items])=>`<h3>${title}</h3><div class="choices">${optionTags(items)}</div>`),'wide');
}
document.addEventListener('click',e=>{
  const el=e.target.closest('[data-choice],[data-play]');
  if(!el||busy)return;
  if(el.dataset.play)chooseByName(el.dataset.play);
  else go('act',{id:el.dataset.choice});
});
function settings(){
  modal('ตั้งค่าโต๊ะ',`<label>${web?'ระดับการคิดของ AI':'เวลาให้ AI คิดต่อการตัดสินใจ'}${speedSelect(prefs.seconds)}</label>
  <p>คุณอยู่ที่นั่ง ${prefs.seat+1} · AI อีก ${V.setup.players-1} คน</p>
  <p>AOI 2 · ${version.model} · ${version.backend} <br>${saveOK?'บันทึกเกมอัตโนมัติในเบราว์เซอร์นี้':'บันทึกเกมไม่ได้'}</p>
  <p>กรอบฟ้าแสดงตำแหน่งที่กดได้ กด “แอ็กชัน” เพื่อดูตัวเลือกทั้งหมดตามกติกา</p>
  <div class="row end"><button class="primary" id="save">ตกลง</button></div>`);
  $('#save').onclick=()=>{prefs.seconds=+$('#speed').value;save();D.close()};
}
function speedSelect(sec){return `<select id="speed">${join([0.25,1,3,5],s=>`<option value="${s}" ${s===sec?'selected':''}>${web?webSpeeds[s]+' · '+webSims[s]+' รอบค้นหา':s+' วินาที'}</option>`)}</select>`}
function newTable(){
  if(busy||!writable)return;
  modal('เริ่มเกมใหม่',`<div class="vista"><b>Age of Innovation</b><span>เล่นคนเดียวกับ AI</span></div>
  <div class="newgrid"><label>จำนวนผู้เล่น<select id="count">${join([2,3,4,5],n=>`<option value="${n}" ${n===4?'selected':''}>${n} คน · คุณ + AI ${n-1} คน</option>`)}</select></label>
  <label>ที่นั่งของคุณ<select id="seat"></select></label>
  <label>การเลือกเผ่า<select id="draft"><option value="0">Standard</option><option value="1">Drafting</option><option value="2">Snake</option><option value="3" selected>Reverse Snake</option><option value="4">Snake · เลือกโบนัสทีหลัง</option></select></label>
  <label>ภาคเสริม<select id="exp"><option value="0">เกมหลัก</option><option value="1">Future &amp; Past · ผสม</option><option value="2">Future &amp; Past · เน้นแผ่นใหม่</option></select></label>
  <label>กระดาน<select id="side"><option value="">ตามจำนวนผู้เล่น</option><option value="0">Standard</option><option value="1">Mini</option></select></label><label>${web?'ระดับ AI':'เวลาคิดของ AI'}${speedSelect(prefs?.seconds||1)}</label></div>
  <p class="muted">เริ่มเกมจะแทนที่เกมที่บันทึกไว้ในเบราว์เซอร์นี้ โต๊ะด่วนใช้ชุดเริ่มต้น 4 คนที่จัดวางแล้ว</p>
  <div class="row end"><button id="quick">โต๊ะด่วน</button><button class="primary" id="create">เริ่มตั้งแต่เลือกเผ่า</button></div>`,'newtable');
  function seats(){
    const n=+$('#count').value;
    $('#seat').innerHTML=join(Array.from({length:n}),(_,i)=>`<option value="${i}">ที่นั่ง ${i+1}</option>`);
    if(n>3 && $('#side').value==='1')$('#side').value='';
    $('#side').options[2].disabled=n>3;
  }
  seats();$('#count').onchange=seats;
  $('#quick').onclick=()=>startGame(QUICK,0,+$('#speed').value,OPENING);
  $('#create').onclick=()=>{
    const q={players:+$('#count').value,draft:+$('#draft').value,seed:crypto.getRandomValues(new Uint32Array(1))[0],expansion:+$('#exp').value};
    if($('#side').value!=='')q.side=+$('#side').value;
    startGame(q,+$('#seat').value,+$('#speed').value);
  };
}
$('#start').onclick=newTable;
$('#settings').onclick=()=>{if(V)settings()};
$('#info').onclick=()=>{if(V){tiles();modal('แผ่นเกมและคะแนน',$('#tiles').innerHTML,'wide')}};
$('#undo').onclick=()=>{const n=undoCount();if(n&&!busy)move('undo',{n})};


// Ink pictograms shared by the scoring track, player ledgers and action spaces.
const glyphs={
  scholar:'M8 9a4 4 0 1 1 8 0l5 5-4 1 2 6H5l2-6-4-1Z',
  tool:'M2 6l10-5 10 5v12l-10 5-10-5Zm0 0 10 6 10-6m-10 6v11',
  coin:'M12 2a10 10 0 1 0 .1 0M12 6a6 6 0 1 0 .1 0M12 9v6',
  power:'M4 4Q12 0 20 4v15Q12 23 4 19ZM14 5l-6 8h5l-2 5 6-8h-5Z',
  spade:'m5 7 3-3 9 10m-5 1 5-5 5 5-1 6-6-1ZM4 3l4 1-3 3Z',
  ship:'M2 14h20l-5 6H7ZM12 12V2l7 9Zm-2 0V5L4 12Z',
  bridge:'M2 19V8h3v2h14V8h3v11h-4a6 6 0 0 0-12 0Z',
  book:'M4 3h14v15H4zM4 18v3h16V6M8 3v15',
  up:'M3 12 12 2l9 10h-5v10H8V12Z',
  home:'M3 20V10l9-7 9 7v10h-7v-7h-4v7Z',
  school:'M6 7q6-7 12 0v13H6ZM4 8h16M4 20h16M11 20v-7h2v7',
  guild:'M2 21V11l8-7 7 5v4l5 2v6Z',
  palace:'M2 21V4l5 5 5-7 5 7 5-5v17h-8v-5h-4v5Z',
  key:'M9 14a5 5 0 1 1 2-4l11 0v6h-3v-3H9Z',
  city:'M2 19h20v3H2Zm2-2V8h3v9Zm6 0V8h4v9Zm7 0V8h3v9ZM2 6l10-5 10 5Z',
  idea:'M8 17C8 14 4 14 4 9a8 8 0 0 1 16 0c0 5-4 5-4 8Zm1 3h6m-5 2h4'
};
const inks={scholar:'#47545a',tool:'#fffcdf',coin:'#f7bd4b',power:'#9843ae',spade:'#8a9a9d',ship:'#3e8c9f',book:'#ba8a56',key:'#f4b140',up:'#478ea7'};
function icon(key,fill=inks[key]||'#b27642'){
  return `<svg class="ico" viewBox="0 0 24 24" fill="${fill}" stroke="#49301b" stroke-width="1.35" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="${glyphs[key]}"/></svg>`;
}
function drawScores(){
  const U=V.setup;
  const stamps=['','home','home','guild','guild','school','palace','palace','spade','up','city','ship','idea'];
  $('#scores').innerHTML=`<strong>คะแนน</strong>`+join(U.round_tiles,(r,i)=>{
    const round=i+1,active=round===V.state.round;
    return `<button data-info="${r}" class="${active?'current':round<V.state.round?'spent':''}" title="รอบ ${round} · ${T[r]}"><small>${round}</small>${icon(stamps[+r.slice(2)])}<b>${T[r].match(/\d+(?= VP)/)?.[0]}<sup>★</sup></b></button>`
  })+`<button data-info="${U.final_tile}" title="${T[U.final_tile]}"><small>◆</small>${icon(['','home','guild','school','home'][+U.final_tile.slice(2)])}<b>${T[U.final_tile].match(/\d+/)[0]}<sup>★</sup></b></button>`;
}
function playTile(name,id,html,title,cls=''){
  const valid=available(name);
  return `<button ${valid?`data-play="${name}"`:`data-info="${id}"`} class="${cls} ${valid?'legal':''}" title="${quote(title)}" aria-label="${quote(title)}">${html}</button>`;
}
function supply(){
  const tokens={B1:'5power',B2:'2up',B3:'2guild',B4:'guild',B5:'6coin',B6:'3spade',B7:'scholar',B8:'1home',B9:'home',P1:'bridge',P2:'scholar',P3:'2tool',P4:'7coin',P5:'spade',P6:'2spade'};
  $('#supply').innerHTML=join([...V.setup.book_actions,'P1','P2','P3','P4','P5','P6'],id=>{
    const [_,qty,k]=tokens[id].match(/(\d*)(\w+)/);
    const isBook=id.startsWith('B'),cost=Number(isBook?T[id][0]:T[id].match(/\d(?=\))/)[0]);
    const n=(isBook?'book ':'power ')+id;
    return playTile(n,id,`<span class="${isBook?'paper':'purple'}">${cost}</span><i>›</i><strong>${qty}${icon(k)}</strong>`,th(n),covered(n)&&!again(n)?'blocked':'');
  });
}
const bookColors=['#f2af36','#3897d9','#be7a40','#a2c7b3'];
function drawMarket(){
  const S=V.state,U=V.setup;
  const symbols={a:'ship',b:'scholar',c:'power',d:'tool',e:'spade',f:'bridge',g:'up',h:'school',i:'power',j:'coin',k:'bridge',l:'home',m:'power'};
  const bonus=join(U.bonus,b=>{
    const owner=S.players.findIndex(p=>p.bonus===b);
    const n=['bonus '+b,'pass '+b,'special '+b].find(available);
    const stripe=owner>=0?color(owner):'#b78d4c';
    return playTile(n,b,`<i style="background:${stripe}">${owner>=0?owner+1:b.toUpperCase()}</i>${icon(symbols[b])}<b>${owner>=0?'✓':(S.open_bonus[b]||0)+'¢'}</b>`,T[b],owner>=0?'taken':'');
  });
  const shelf=join(Object.entries(U.innovations),([k,d])=>playTile('innovation '+k,k,icon('idea')+k,about(k),'innovation '+(S.innovations_left.includes(k)?'':'spent')+(d.startsWith('split')?' split':'')));
  const courses=join(Object.entries(U.competencies).sort((a,b)=>a[1][1]-b[1][1]||DISC.indexOf(cap(a[1][0]))-DISC.indexOf(cap(b[1][0]))),([k,[d,r]])=>playTile('competency '+k,k,`<i style="background:${bookColors[DISC.indexOf(cap(d))]}"></i>${k}<small>+${3-r}</small>`,about(k),'course '+(S.competencies_left[k]?'':'spent')));
  $('#market').innerHTML=`<div class="bonusbar">${bonus}</div><h3>Innovations</h3><div class="shelves">${shelf}</div><h3>Competencies</h3><div class="shelves">${courses}</div>`;
}
function portrait(q){return `<i class="portrait" style="background-position:${q%2*100}% ${Math.floor(q%4/2)*100}%"></i>`}
function drawSeats(){
  const S=V.state;
  $('#seats').innerHTML=join(S.players,(p,q)=>{
    const mine=human.has(q),turn=V.who===q,i=V.incomes[q],c=color(q);
    const stats=[['tool','เครื่องมือ',p.tools],['coin','เหรียญ',p.coins],['scholar','Scholar',p.scholars],['key','กุญแจ',p.keys]];
    return `<button class="seat ${turn?'active':''}" style="--tint:${c}" onclick="playerDetails(${q})">
      <span class="badge">${portrait(q)}<span><b>${nameOf(q)} ${p.passed?'<small>ผ่านแล้ว</small>':turn?'<small>กำลังเล่น</small>':''}</b><em>${p.display?cap(p.display)+' · ':''}${p.faction?cap(p.faction):'เลือกเผ่า'}</em></span><strong>${p.vp} <i>★</i></strong></span>
      <span class="res bowls">${join(p.bowls,(v,j)=>`<span title="Power ถ้วย ${'I'.repeat(j+1)}"><i>${'I'.repeat(j+1)}</i>${v}</span>`)}<span title="ระยะเรือในขั้นปัจจุบัน">${icon('ship')}${p.sail+(p.competencies.includes('C16')?1:0)+(p.bonus==='a' && V.ask==='main'?1:0)}</span></span>
      <span class="res">${join(stats,([k,label,v])=>`<span title="${label}">${icon(k,k==='scholar'?c:undefined)}${v}</span>`)}</span>
      <span class="res books">${join(p.books,(v,d)=>`<span title="${DISC[d]}">${icon('book',bookColors[d])}${v}</span>`)}</span>
      <span class="res incoming" title="รายได้รอบถัดไป">${join(['tools','coins','scholars','power'],(k,j)=>`<span>${icon(['tool','coin','scholar','power'][j])}+${i[k]}</span>`)}</span>
    </button>`;
  });
}
function historyEntries(all=false){
  return join(V.log.slice(all?0:-24).reverse(),([q,name,ask,n,lock],i)=>`<article><b>${dot(q)} ${nameOf(q)}</b><small>#${V.log.length-i}</small><div>${th(name,ask,n)}${lock?' · Lock Breaker':''}</div></article>`);
}
function drawTurn(){
  const mine=isMine(),ask=V.ask,over=V.who<0,round=V.state.round;
  $('#round').innerHTML=`<b>${over?'จบเกม':round?'รอบ '+round+' / 6':'เตรียมเกม'}</b><div>${join([1,2,3,4,5,6],n=>`<i class="${n===round?'on':n<round?'done':''}"></i>`)}</div>`;
  $('#ask').innerHTML=over?'จบเกม':`${portrait(V.who)}<div><b>${mine?'ตาคุณ':actor(V.who)}</b> ${mine?(ask==='main'?'เลือกหนึ่งแอ็กชัน':asked(ask,V.amount)):'กำลังคิด<span class="thinking">…</span>'}</div>`;
  const actions=V.legal,passes=actions.filter(a=>a.name.startsWith('pass')),conv=actions.filter(a=>a.name.startsWith('convert '));
  $('#controls').innerHTML=over?'<button class="primary" onclick="results()">ดูคะแนน</button>':mine?`${passes.length?'<button id="pass">ผ่าน</button>':''}<button class="primary" id="actions">แอ็กชันทั้งหมด</button>${conv.length?'<button id="convert">แลกทรัพยากร</button>':''}`:'<span class="muted">รอผู้เล่น AI</span>';
  if(mine){
    $('#actions').onclick=()=>options(asked(ask,V.amount),actions);
    if(passes.length)$('#pass').onclick=()=>options('ผ่านรอบนี้',passes);
    if(conv.length)$('#convert').onclick=()=>options('แลกทรัพยากร',conv);
  }
  const extras=mine?actions.filter(a=>!hexOf(a.name)&&!a.name.startsWith('bridge ')&&(ask!=='main'||/^(tunnel|flight|moles|sail|terra |terra$|special )/.test(a.name))):[];
  $('#extras').innerHTML=extras.length?optionTags(extras):'';
  $('#undo').disabled=!undoCount();
}
let overview=false;
function fitTable(){
  const surface=$('main');
  surface.style.zoom='';
  surface.style.width='';
  if(!overview||!V)return;
  const w=Math.max(1300,Math.min(innerWidth,2000));
  surface.style.width=w+'px';
  const h=innerHeight-Math.max(0,surface.getBoundingClientRect().top)-8;
  const height=Math.max($('#field').offsetHeight,$('#seats').offsetHeight)+18;
  surface.style.zoom=String(Math.max(.15,Math.min((document.documentElement.clientWidth-4)/w,h/height,1)));
}
$('#fit').onclick=()=>{
  overview=!overview;
  document.body.classList.toggle('overview',overview);
  $('#fit').setAttribute('aria-pressed',String(overview));
  $('#fit').textContent=overview?'ขนาดเดิม':'ทั้งโต๊ะ';
  window.scrollTo(0,0);
  fitTable();
};
window.addEventListener('resize',fitTable);
function draw(){
  $('#start').disabled=false;
  drawTurn();board();drawScores();supply();drawTowers();drawMarket();drawMats();drawSeats();
  $('#log').innerHTML=historyEntries();$('#log').scrollTop=0;fitTable();
}
$('#journal h2').innerHTML='บันทึกการเล่น <button id="showLog">ดูทั้งหมด</button>';
$('#showLog').onclick=()=>V&&modal('บันทึกการเล่น',historyEntries(true));
document.addEventListener('click',e=>{
  const id=e.target.closest('[data-info]')?.dataset.info;
  if(id)explain(id.length===1?'โบนัส '+id.toUpperCase():id,about(id));
});
async function ready(){
  if(!navigator.locks)return launch();
  await navigator.locks.request('lazanboard-aoi-turn',{ifAvailable:true},async lock=>{
    if(!lock){
      writable=false;
      $('#ask').textContent='เกมเปิดอยู่ในแท็บอื่น';
      $('#controls').innerHTML='<button onclick="location.reload()">โหลดอีกครั้ง</button>';
      return;
    }
    await launch();
    await new Promise(resolve=>addEventListener('pagehide',resolve,{once:true}));
  });
}
addEventListener('pageshow',e=>{if(e.persisted)location.reload()});
ready();
