'use strict';
// Seat ownership is enforced in this controller. A user decision is never sent to the AI.
const QUICK={players:4,draft:3,expansion:0,seed:202};
const OPENING=[1669,1679,1682,1673,1684,1671,1677,1655,1686,1663,1652,1642,1665,1662,1646,1675,1616,3,97,41,21,16,95,63,28,166,1631,1618];
const KEY='lazanboard.aoi.saved.v1', D=$('#dialog'), body=$('#body');
let prefs,version={},timer,paused=false,writable=false,saveOK=true;
const langButton = $('#language');
bindLanguageSwitch(langButton);
const libraryLink = $('header a');
libraryLink.href += '&lang=' + language;
if(EN){
  libraryLink.title='Game library';
  libraryLink.setAttribute('aria-label',libraryLink.title);
  $('#undo').title='Undo your last decision and the bot moves that followed';
  $('#undo span').textContent='Undo';
  $('#fit').title='Fit the map and all player boards on screen';
  $('#fit').textContent='Full table';
  $('#info').title='View tiles and scoring';
  $('#info').textContent='Tiles';
  $('#settings').title='Settings';
  $('#settings').setAttribute('aria-label','Settings');
  $('#start').textContent='＋ New game';
  $('#close').setAttribute('aria-label','Close');
  $('#ask').textContent='Loading the table and bots…';
}
$('#undo').setAttribute('aria-label',tr('ย้อนกลับ','Undo'));
$('#help').title=tr('วิธีเล่น','Help');
$('#help').setAttribute('aria-label',$('#help').title);
$('#help').onclick=()=>{
  const tips=[
    [tr('เริ่มตาแรก','Your first move'),tr('แตะช่องกรอบฟ้าเพื่อดูตาที่เดินได้ หรือเปิด “แอ็กชันทั้งหมด” กด “กลับไปเลือก” เพื่อเปลี่ยนใจ หรือ “ยืนยัน” เพื่อเดินจริง','Tap a blue outline or open All actions to see your legal moves. Back cancels a preview. Confirm plays that move.')],
    [tr('แผ่นเกมและความสามารถ','Tiles and abilities'),tr('แตะแผ่นนวัตกรรมเพื่อดูหนังสือที่ต้องจ่ายและผลที่ได้ แตะชื่อเผ่าบนบอร์ดผู้เล่นเพื่ออ่านความสามารถ ปุ่มแผ่นเกมรวมคะแนนแต่ละรอบไว้ด้วย','Tap an Innovation to see its cost and effect. Open a player board for faction abilities. Tiles shows scoring for each round.')],
    [tr('หอวิชาและทรัพยากร','Science and resources'),tr('บนหอวิชา กด +3 หรือ +2 เพื่อวาง Scholar ไว้ที่หอ หรือ +1 เพื่อส่งแล้วรับกลับ ถ้าอยากแลกของ ให้กด “แลกทรัพยากร” ก่อนเลือกแอ็กชันหลัก','On a Science track, +3 or +2 places a Scholar there. +1 returns the Scholar to you. Use Conversions to trade resources before your main action.')],
    [tr('ผ่านและย้อนกลับ','Passing and undoing'),tr('กด “ผ่าน” เมื่อเล่นรอบนี้พอแล้ว เลือกโบนัสรอบถัดไปถ้ามี กด ↶ เพื่อย้อนถึงก่อนตัดสินใจล่าสุด รวมตาของบอตหลังจากนั้น','Pass ends your round. Pick a bonus for the next round when prompted. Undo takes you back to your last decision, including any bot replies.')],
    [tr('เล่นต่อ','Resume'),tr('เกมบันทึกในเบราว์เซอร์นี้อัตโนมัติ หากเปิดซ้ำ ให้กด “เล่นในแท็บนี้” เพื่อย้ายมาเล่นต่อ','The game saves in this browser. If you open the table twice, choose Play here to move to the new tab.')]
  ];
  modal(tr('วิธีเล่น','Help'),join(tips,([title,text])=>`<h3>${title}</h3><p>${text}</p>`),'guide');
};
const isMine=()=>writable && V && V.who>=0 && human.has(V.who);
const available=name=>!!(isMine() && !busy && V.legal.some(a=>a.name===name));
const quote=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;');
const join=(a,f)=>a.map(f).join('');
const nameOf=q=>human.has(q)?tr('คุณ','You'):'AI '+(q+1);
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
  if(!writable)return;
  try{localStorage.setItem(KEY,JSON.stringify({...prefs,ids:V.ids}));}
  catch(e){saveOK=false;message(tr('บันทึกในเบราว์เซอร์ไม่ได้ กรุณาเปิดพื้นที่จัดเก็บในเครื่อง','Could not save. Allow this site to store data in your browser.'))}
}
function schedule(){
  clearTimeout(timer);
  if(!writable||busy||paused||D.open||!V||V.who<0||isMine())return;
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
  langButton.disabled=true;document.body.classList.add('busy');$('#undo').disabled=true;
  let success=false;
  try{
    const next=await call(path,q);
    if(config){prefs=config;human=new Set([config.seat])}
    V=next;save();success=true;
  }catch(e){
    paused=true;
    message(tr('ดำเนินการไม่สำเร็จ · ','Move failed · ')+wrong(e.message)+tr(' · โหลดหน้าอีกครั้งเพื่อลองใหม่',' · Reload the page to try again.'));
    if(!V){$('#ask').textContent=tr('เปิดโต๊ะไม่สำเร็จ','Could not open the table');$('#controls').innerHTML=`<button onclick="location.reload()">${tr('ลองใหม่','Try again')}</button>`}
  }finally{busy=false;langButton.disabled=Boolean(V && !saveOK);document.body.classList.remove('busy')}
  if(V){
    if(config){selectPanel('map');window.scrollTo(0,0)}
    else if(narrow.matches&&isMine()){
      if(['place','bridge','spades','free guild','neutral','place guild','free workshop','projection','lizard workshop','downgrade'].includes(V.ask))selectPanel('map');
      else if(['levels','levels in one'].includes(V.ask))selectPanel('science');
      else if(V.ask==='competency')selectPanel('market');
      else if(V.ask!=='main')window.scrollTo(0,0);
    }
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
    message(tr('เปิดโต๊ะไม่ได้ · ','Could not open the table · ')+e.message);$('#ask').textContent=tr('กรุณาโหลดหน้าอีกครั้ง','Reload the page to try again.');
  }
}
function playerDetails(q){
  players();
  modal(actor(q),$('#players').children[q].outerHTML);
}
function explain(title,content){modal(title,`<div class="card">${content}</div>`)}
function results(){
  let rows=V.state.players.map((p,q)=>({q,v:p.vp})).sort((a,b)=>b.v-a.v);
  modal(tr('คะแนนจบเกม','Final scores'),`<div class="standings">${join(rows,({q,v})=>`<section><div>${dot(q)} ${actor(q)} <b>${v} VP</b></div><small>${tr('พื้นที่ ','Area ')}${V.final_parts[q][0]} · ${tr('วิชา ','Science ')}${V.final_parts[q][1]} · ${tr('ทรัพยากรสุทธิ ','Net resources ')}${V.final_parts[q][2]}</small></section>`)}</div><button class="primary" onclick="newTable()">${tr('เริ่มเกมใหม่','New game')}</button>`);
}
function chooseByName(name){
  if(available(name))pick(V.legal.filter(a=>a.name===name));
}
function go(path,q){if(path==='act' && isMine())pick(V.legal.filter(a=>a.id===+q.id))}
function pick(list){
  if(!isMine()||busy||!list.length)return;
  if(list.length>1){options(tr('เลือกแอ็กชันที่ช่อง ','Choose a move at ')+displayHex(hexOf(list[0].name)),list);return}
  const a=list[0],same=V;
  if(!V.legal.includes(a))return;
  board.focus(a.name);
  const tileId=/^(?:innovation|competency|bonus|pass|special) ([a-m]|I[0-9]+|C[0-9]+)$/.exec(a.name)?.[1];
  const detail=tileId?tileDetails(tileId):'';
  modal(tr('ยืนยันการเล่น','Confirm move'),`<div class="summary">${detail&&!covered(a.name)?(/^(innovation|special) /.test(a.name)?th(a.name):th(a.name).split(' · ')[0]):say(a)}</div>${detail}
  <div class="row end"><button class="back">${tr('กลับไปเลือก','Back')}</button><button class="primary" id="confirm">${tr('ยืนยัน','Confirm')}</button></div>`,'confirm');
  $('.back').onclick=()=>D.close();
  $('#confirm').onclick=()=>{if(same===V)move('act',{id:a.id})};
}
const groupOf=n=>/^pass/.test(n)?tr('ผ่าน','Pass'):/^convert/.test(n)?tr('แลกทรัพยากร','Conversions'):/^(power|book) /.test(n)?'Power & Books':/^scholar /.test(n)?tr('ส่ง Scholar','Send a Scholar'):hexOf(n)||/^bridge /.test(n)?tr('กระดาน','Map'):/^faction /.test(n)?tr('เผ่า','Faction'):/^display /.test(n)?tr('ภูมิประเทศ','Terrain'):/^palace tile /.test(n)?'Palace':/^bonus /.test(n)?tr('โบนัส','Bonus'):tr('แอ็กชัน','Actions');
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
  if(!V||!prefs||busy)return;
  const current=V,{players,side,expansion=0}=V.setup;
  const rows=[
    [tr('จำนวนผู้เล่น','Players'),tableSeats(players)],
    [tr('ที่นั่งของคุณ','Your seat'),tr(`ที่นั่ง ${prefs.seat+1}`,`Seat ${prefs.seat+1}`)],
    [tr('วิธีดราฟต์','Draft format'),tableDrafts[prefs.options.draft]],
    [tr('กระดาน','Map'),side==='1-3'?'Mini':'Standard'],
    [tr('ภาคเสริม','Expansion'),tableExpansions[expansion]]
  ];
  const storage=writable?(saveOK?tr('บันทึกเกมอัตโนมัติในเบราว์เซอร์นี้','Autosave is on for this browser.'):tr('บันทึกเกมไม่ได้','Autosave unavailable.')):tr('แท็บนี้ดูได้อย่างเดียว','This tab is read-only.');
  modal(tr('ตั้งค่าเกม','Settings'),`<dl class="setup-options">${join(rows,([term,value])=>`<dt>${term}</dt><dd>${value}</dd>`)}</dl>
  <label>${aiLabel()}${speedSelect(prefs.seconds)}</label>
  <p class="muted">AOI 2 · ${version.model} · ${version.backend}<br>${storage}</p>
  <div class="row end"><button id="return">${tr('กลับไปที่โต๊ะ','Back to table')}</button>${writable?`<button class="primary" id="save">${tr('บันทึก','Save')}</button>`:''}</div>`);
  $('#return').onclick=()=>D.close();
  $('#speed').disabled=!writable;
  if(writable)$('#save').onclick=()=>{
    if(busy||!writable||current!==V)return;
    prefs.seconds=+$('#speed').value;save();D.close();
  };
}
const tableDrafts=['Standard','Drafting','Snake draft','Reverse Snake draft',tr('Snake · เลือกโบนัสท้ายสุด','Snake draft (bonus last)')];
const tableExpansions=[tr('เกมหลัก','Base game'),'Future &amp; Past · '+tr('ผสม','mixed'),'Future &amp; Past · '+tr('เน้นแผ่นใหม่','more new tiles')];
function tableSeats(n){return tr(`${n} คน · คุณ + บอต ${n-1} คน`,`${n} players · You + ${n-1} ${n===2?'bot':'bots'}`)}
function aiLabel(){return web?tr('ระดับ AI','Bot search'):tr('เวลาคิดของ AI','Time per bot move')}
function speedSelect(sec){
  const label=s=>web ? webSpeeds[s]+' · '+webSims[s]+tr(' รอบค้นหา',' simulations') : s+tr(' วินาที',s===1?' second':' seconds');
  return `<select id="speed">${join([0.25,1,3,5],s=>`<option value="${s}" ${s===sec?'selected':''}>${label(s)}</option>`)}</select>`
}
function newTable(){
  if(!V||!prefs||busy||!writable)return;
  const current=V,round=V.state.round,finished=V.who<0;
  const status=finished?tr('จบเกม','Final scores'):round?tr(`รอบ ${round}/6`,`Round ${round}/6`):tr('เตรียมเกม','Setup');
  const list=items=>join(items,(text,i)=>`<option value="${i}">${text}</option>`);
  const fresh=prefs.floor===OPENING.length && V.ids.length===OPENING.length && V.ids.every((id,i)=>id===OPENING[i]);
  const canStart=()=>writable&&!busy&&current===V;
  modal(tr('เกมใหม่','New game'),`<div id="setupForm">
    <div class="setup-resume"><span><b>${status}</b> · ${tableSeats(V.setup.players)}</span>
      <button id="resume">${finished?tr('ดูคะแนน','View scores'):tr('เล่นต่อ','Continue')}</button></div>
    <h3>${tr('ตั้งค่าโต๊ะใหม่','Set up a table')}</h3>
    <div class="newgrid">
      <label>${tr('จำนวนผู้เล่น','Players')}<select id="count">${join([2,3,4,5],n=>`<option value="${n}">${tableSeats(n)}</option>`)}</select></label>
      <label>${tr('ที่นั่งของคุณ','Your seat')}<select id="seat" aria-describedby="draftHelp"></select></label>
      <label>${tr('วิธีดราฟต์','Draft format')}<select id="draft" aria-describedby="draftHelp">${list(tableDrafts)}</select></label>
      <label>${tr('ภาคเสริม','Expansion')}<select id="exp">${list(tableExpansions)}</select></label>
      <label>${tr('กระดาน','Map')}<select id="side" aria-describedby="mapHelp"><option value=""></option><option value="0">Standard</option><option value="1">Mini</option></select></label>
      <label>${aiLabel()}${speedSelect(prefs.seconds)}</label>
    </div>
    <div class="setup-help muted" aria-live="polite"><p id="draftHelp"></p><p id="mapHelp"></p></div>
    <div class="row end"><button class="primary" id="create">${tr('เริ่มเกม','Start game')}</button></div>
    <div class="setup-quick"><span>${tr('เกมหลัก 4 คน เริ่มรอบแรกด้วยเผ่า Moles ใช้เฉพาะค่า AI ด้านบน','Base game, 4 players. Start round 1 as the Moles. Only the bot setting carries over.')}</span>
      <button id="quick">${tr('โต๊ะด่วน','Quick start')}</button></div>
  </div><div id="replaceGame" hidden></div>`,'newtable');
  const count=$('#count'),seat=$('#seat'),side=$('#side'),draft=$('#draft'),exp=$('#exp');
  count.value=V.setup.players;draft.value=prefs.options.draft;exp.value=V.setup.expansion??0;
  side.value=prefs.options.side??'';
  function explainSetup(){
    const n=+count.value,mode=+draft.value,first=(mode===0||mode===3)?n:1;
    const snake=tr('สลับทิศทุกรอบ เลือกโบนัสรอบไหนก็ได้','Alternate direction each lap. Take a bonus on any lap.');
    const format=[
      tr('เลือกชุดสำเร็จคนละชุด','Choose one preset per player.'),
      tr('เลือกทีละแผ่นตามลำดับ 3 รอบ แล้วย้อนลำดับเลือกโบนัส','Pick in order for three laps, then take bonuses in reverse.'),
      snake,snake,
      tr('สลับทิศ 3 รอบ แล้วเลือกโบนัสรอบสุดท้าย','Alternate for three laps. Pick bonuses on the last lap.')
    ][mode];
    const pick=seat.value===String(first-1)?tr('คุณเลือกก่อน','You pick first.'):tr(`ที่นั่ง ${first} เลือกก่อน`,`Seat ${first} picks first.`);
    const start=seat.value==='0'?tr('คุณเริ่มรอบแรก','You start round 1.'):tr('ที่นั่ง 1 เริ่มรอบแรก','Seat 1 starts round 1.');
    $('#draftHelp').textContent=`${pick} ${start} ${format}`;
    $('#mapHelp').textContent=n>3?tr('โต๊ะ 4–5 คนใช้กระดาน Standard เท่านั้น','Tables with 4 or 5 players use the Standard map.'):tr('กระดาน Mini ใช้ได้กับโต๊ะ 2–3 คน','Mini is available for 2 or 3 players.');
  }
  function seats(value){
    const n=+count.value;
    seat.innerHTML=join(Array.from({length:n}),(_,i)=>`<option value="${i}">${tr('ที่นั่ง','Seat')} ${i+1}</option>`)+`<option value="random">${tr('สุ่มที่นั่ง','Random seat')}</option>`;
    seat.value=value==='random'||+value<n?value:0;
    if(n>3&&side.value==='1')side.value='';
    side.options[2].disabled=n>3;
    side.options[0].textContent=tr('อัตโนมัติ','Auto')+' · '+(n===2?'Mini':'Standard');
    explainSetup();
  }
  seats(prefs.seat);
  count.onchange=()=>seats(seat.value);
  draft.onchange=seat.onchange=explainSetup;
  $('#resume').onclick=()=>finished?results():D.close();
  function begin(options,position,opening=[]){
    if(!canStart())return;
    const speed=+$('#speed').value;
    const start=()=>{if(canStart())startGame(options,position,speed,opening)};
    if(fresh)return start();
    const form=$('#setupForm'),warning=$('#replaceGame');
    const size=tableSeats(options.players);
    form.hidden=true;
    warning.hidden=false;
    warning.innerHTML=`<h3>${tr('เริ่มเกมแทนเกมเดิมไหม','Replace this game?')}</h3>
      <p class="setup-warning">${tr(`เกมเดิม (${status}) จะถูกแทนที่ ย้อนกลับมาเล่นไม่ได้`,`Your current game (${status}) will be lost. You can’t undo this.`)}</p>
      <p>${size} · ${tableExpansions[options.expansion]} · ${opening.length?tr('โต๊ะด่วน','Quick start'):tableDrafts[options.draft]}</p>
      <div class="row end"><button id="editSetup">${tr('กลับไปตั้งค่า','Back')}</button>
      <button id="replace" class="primary">${tr('เริ่มเกมแทนเกมเดิม','Replace saved game')}</button></div>`;
    $('#editSetup').onclick=()=>{warning.hidden=true;form.hidden=false;$(opening.length?'#quick':'#create').focus()};
    $('#replace').onclick=start;
    $('#editSetup').focus();
  }
  $('#quick').onclick=()=>begin(QUICK,0,OPENING);
  $('#create').onclick=()=>{
    const [seed,draw]=crypto.getRandomValues(new Uint32Array(2));
    const q={players:+count.value,draft:+draft.value,seed,expansion:+exp.value};
    if(side.value!=='')q.side=+side.value;
    begin(q,seat.value==='random'?draw%q.players:+seat.value);
  };
}
$('#start').onclick=newTable;
$('#settings').onclick=()=>{if(V)settings()};
$('#info').onclick=()=>{if(V){tiles();modal(tr('แผ่นเกมและคะแนน','Tiles and scoring'),$('#tiles').innerHTML,'wide')}};
$('#undo').onclick=()=>{const n=undoCount();if(n&&!busy&&writable)move('undo',{n})};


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
  $('#scores').innerHTML=`<strong>${tr('คะแนน','Score')}</strong>`+join(U.round_tiles,(r,i)=>{
    const round=i+1,active=round===V.state.round;
    return `<button data-info="${r}" class="${active?'current':round<V.state.round?'spent':''}" title="${tr('รอบ','Round')} ${round} · ${T[r]}"><small>${round}</small>${icon(stamps[+r.slice(2)])}<b>${T[r].match(/\d+(?= VP)/)?.[0]}<sup>★</sup></b></button>`
  })+`<button data-info="${U.final_tile}" title="${T[U.final_tile]}"><small>◆</small>${icon(['','home','guild','school','home'][+U.final_tile.slice(2)])}<b>${T[U.final_tile].match(/\d+/)[0]}<sup>★</sup></b></button>`;
}
function tileDetails(id){
  const S=V.state, U=V.setup;
  const lines=[];
  const row=(name,value)=>lines.push(`<section><b>${name}</b><div>${quote(value)}</div></section>`);
  if(/^I[0-9]+$/.test(id)){
    if(S.innovations_left.includes(id))row(tr('ราคาสำหรับคุณ','Your cost'),innovationPrice(id,prefs.seat));
    else{
      const owner=S.players.findIndex(p=>p.innovations.includes(id));
      if(owner!==-1)row(tr('เจ้าของ','Owner'),actor(owner));
    }
    row(tr('ผลของแผ่น','Effect'),MORE[id]||T[id]);
  }else if(/^C[0-9]+$/.test(id)){
    const slot=U.competencies[id];
    if(slot){
      const [d,r]=slot;
      row(tr('เมื่อหยิบ','When taken'),cap(d)+' +'+(3-r)+(r?' · '+tr(`หนังสือ ${r} เล่ม`,enCount(r,'book')):''));
    }
    row(tr('ความสามารถ','Ability'),T[id]);
    row(tr('เหลือ','Remaining'),S.competencies_left[id]||0);
  }else if(id.length===1){
    const owner=S.players.findIndex(p=>p.bonus===id);
    row(tr('โบนัสประจำรอบ','Round bonus'),T[id]);
    if(owner>=0)row(tr('ผู้ถือ','Held by'),actor(owner));
    else if(Object.hasOwn(S.open_bonus,id))row(tr('เหรียญที่ได้เมื่อหยิบ','Coins on this tile'),S.open_bonus[id]);
  }else if(/^PL/.test(id))row(tr('ผลของวัง','Palace effect'),PAL[Number(id.slice(2))]);
  else row(tr('ผลของแผ่น','Effect'),/^[BP]\d+$/.test(id)?th((id[0]==='B'?'book ':'power ')+id):about(id));
  return `<div class="tile-details">${lines.join('')}</div>`;
}
function showTile(id){
  const title=id.length===1?tr('โบนัส ','Bonus ')+id.toUpperCase():/^PL/.test(id)?'Palace '+id.slice(2):/^I/.test(id)?id+' · '+T[id]:id;
  modal(title,tileDetails(id)+`<div class="row end"><button onclick="D.close()">${tr('กลับไปที่โต๊ะ','Back to table')}</button></div>`);
}
function playTile(name,id,html,title,cls=''){
  const valid=available(name);
  const label=valid?say(V.legal.find(a=>a.name===name)):tr('ดูรายละเอียด · ','View details · ')+title;
  return `<button data-tile="${id}" ${valid?`data-play="${name}"`:`data-info="${id}"`} class="${cls} ${valid?'legal':''}" title="${quote(title)}" aria-label="${quote(label)}">${html}</button>`;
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
  // Standard drafts bind one bonus to each faction/terrain set. Only
  // selected sets and the three spare tiles belong on the shared row.
  const bonusIds=U.bonus ?? [...new Set([
    ...U.spare_bonus,...U.sets.map(set=>set.bonus)
  ])].filter(b=>Object.hasOwn(S.open_bonus,b)||S.players.some(p=>p.bonus===b));
  const bonus=join(bonusIds,b=>{
    const owner=S.players.findIndex(p=>p.bonus===b);
    const n=['bonus '+b,'pass '+b,'special '+b].find(available);
    const stripe=owner>=0?color(owner):'#b78d4c';
    return playTile(n,b,`<b><i style="background:${stripe}">${b.toUpperCase()}</i>${icon(symbols[b])} ${owner>=0?nameOf(owner):'+'+(S.open_bonus[b]||0)+'¢'}</b><span>${quote(briefTile(b))}</span>`,T[b],owner>=0?'taken':'');
  });
  const shelf=join(Object.entries(U.innovations),([k,d])=>{
    const hue=d.split('_').slice(1).map(key=>bookColors[DISC.indexOf(cap(key))]);
    const bar=hue.length===2?`linear-gradient(90deg,${hue[0]} 50%,${hue[1]} 50%)`:hue[0];
    return playTile('innovation '+k,k,`<b><i style="background:${bar}"></i>${k}</b><span>${quote(briefTile(k))}</span>`,k+' · '+about(k)+' · '+innovationPrice(k,prefs.seat),'innovation '+(S.innovations_left.includes(k)?'':'spent')+(d.startsWith('split')?' split':''));
  });
  const courses=join(Object.entries(U.competencies).sort((a,b)=>a[1][1]-b[1][1]||DISC.indexOf(cap(a[1][0]))-DISC.indexOf(cap(b[1][0]))),([k,[d,r]])=>playTile('competency '+k,k,`<b><i style="background:${bookColors[DISC.indexOf(cap(d))]}"></i>${k} <small>+${3-r}</small></b><span>${quote(briefTile(k))}</span>`,about(k),'course '+(S.competencies_left[k]?'':'spent')));
  $('#market').innerHTML=`<h3>${tr('โบนัส','Bonuses')} <small>${tr('แตะแผ่นเพื่อดูผล','Tap a tile for details')}</small></h3><div class="bonusbar">${bonus}</div><h3>${tr('นวัตกรรม','Innovations')}</h3><div class="shelves">${shelf}</div><h3>${tr('ความชำนาญ','Competencies')}</h3><div class="shelves">${courses}</div>`;
}
function portrait(q){return `<i class="portrait" style="background-position:${q%2*100}% ${Math.floor(q%4/2)*100}%"></i>`}
function drawSeats(){
  const S=V.state;
  $('#seats').innerHTML=join(S.players,(p,q)=>{
    const mine=human.has(q),turn=V.who===q,i=V.incomes[q],c=color(q);
    const stats=[['tool',tr('เครื่องมือ','Tools'),p.tools],['coin',tr('เหรียญ','Coins'),p.coins],['scholar','Scholar',p.scholars],['key',tr('กุญแจ','Keys'),p.keys]];
    return `<button class="seat ${turn?'active':''}" style="--tint:${c}" onclick="playerDetails(${q})">
      <span class="badge">${portrait(q)}<span><b>${nameOf(q)} ${p.passed?`<small>${tr('ผ่านแล้ว','Passed')}</small>`:turn?`<small>${tr('กำลังเล่น','Playing')}</small>`:''}</b><em>${p.display?cap(p.display)+' · ':''}${p.faction?cap(p.faction):tr('เลือกเผ่า','Pick a faction')}</em></span><strong>${p.vp} <i>★</i></strong></span>
      <span class="res bowls">${join(p.bowls,(v,j)=>`<span title="${tr('Power ถ้วย','Power bowl')} ${'I'.repeat(j+1)}"><i>${'I'.repeat(j+1)}</i>${v}</span>`)}<span title="${tr('ระยะเรือในขั้นปัจจุบัน','Current sailing range')}">${icon('ship')}${p.sail+(p.competencies.includes('C16')?1:0)+(p.bonus==='a' && V.ask==='main'?1:0)}</span></span>
      <span class="res">${join(stats,([k,label,v])=>`<span aria-label="${label} ${v}" title="${label}">${icon(k,k==='scholar'?c:undefined)}${v}</span>`)}</span>
      <span class="res books">${join(p.books,(v,d)=>`<span aria-label="${DISC[d]} ${v}" title="${DISC[d]}">${icon('book',bookColors[d])}${v}</span>`)}</span>
      <span class="res incoming" title="${tr('รายได้รอบถัดไป','Next round’s income')}">${join(['tools','coins','scholars','power'],(k,j)=>`<span>${icon(['tool','coin','scholar','power'][j])}+${i[k]}</span>`)}</span>
    </button>`;
  });
}
function historyEntries(all=false){
  return join(V.log.slice(all?0:-24).reverse(),([q,name,ask,n,lock],i)=>`<article><b>${dot(q)} ${nameOf(q)}</b><small>#${V.log.length-i}</small><div>${th(name,ask,n)}${lock?' · Lock Breaker':''}</div></article>`);
}
function drawTurn(){
  const mine=isMine(),ask=V.ask,over=V.who<0,round=V.state.round;
  $('#round').innerHTML=`<b>${over?tr('จบเกม','Game over'):round?tr('รอบ ','Round ')+round+' / 6':tr('เตรียมเกม','Setup')}</b><div>${join([1,2,3,4,5,6],n=>`<i class="${n===round?'on':n<round?'done':''}"></i>`)}</div>`;
  $('#ask').innerHTML=over?tr('จบเกม','Game over'):`${portrait(V.who)}<div><b>${mine?tr('ตาคุณ','Your turn'):actor(V.who)}</b> ${mine?(ask==='main'?tr('เลือกหนึ่งแอ็กชัน','Choose an action'):asked(ask,V.amount)):tr('กำลังคิด','Thinking')+'<span class="thinking">…</span>'}</div>`;
  if(mine){
    let hint='';
    if(ask==='main'&&V.log.slice(prefs.floor).filter(([q,,step])=>human.has(q)&&step==='main').length<2)
      hint=tr('แตะกรอบฟ้าเพื่อดูตัวเลือกก่อนยืนยัน','Tap a blue outline to preview a move.');
    if(ask==='bridge')hint=tr('แตะเส้นสีฟ้าระหว่างสองฝั่ง','Tap a blue span between the banks.');
    if(hint)$('#ask div').insertAdjacentHTML('beforeend',`<small class="hint">${hint}</small>`);
  }
  const actions=V.legal,passes=actions.filter(a=>a.name.startsWith('pass')),conv=actions.filter(a=>a.name.startsWith('convert '));
  const pass=passes.length?`<button id="pass">${tr('ผ่าน','Pass')}</button>`:'';
  const convert=conv.length?`<button id="convert">${tr('แลกทรัพยากร','Conversions')}</button>`:'';
  $('#controls').innerHTML=over ? `<button class="primary" onclick="results()">${tr('ดูคะแนน','View scores')}</button>`
    : mine ? `${pass}<button class="primary" id="actions">${tr('แอ็กชันทั้งหมด','All actions')}</button>${convert}`
    : `<span class="muted">${tr('รอผู้เล่น AI','Waiting for bot')}</span>`;
  if(!writable)drawTurnViewer();
  if(mine){
    $('#actions').onclick=()=>options(asked(ask,V.amount),actions);
    if(passes.length)$('#pass').onclick=()=>options(tr('ผ่านรอบนี้','Pass this round'),passes);
    if(conv.length)$('#convert').onclick=()=>options(tr('แลกทรัพยากร','Conversions'),conv);
  }
  const extras=mine?actions.filter(a=>!hexOf(a.name)&&!a.name.startsWith('bridge ')&&(ask!=='main'||/^(tunnel|flight|moles|sail|terra |terra$|special )/.test(a.name))):[];
  $('#extras').innerHTML=extras.length?optionTags(extras):'';
  $('#undo').disabled=!writable||!undoCount();
}
const narrow=matchMedia('(max-width:760px)');
const panelNames={map:tr('แผนที่','Map'),science:tr('หอวิชา','Science'),market:tr('ตลาด','Market'),players:tr('ผู้เล่น','Players'),log:tr('บันทึก','Log')};
$('#panes').setAttribute('aria-label',tr('ส่วนของโต๊ะ','Table sections'));
$('#panes').innerHTML=join(Object.entries(panelNames),([id,text])=>`<button data-pane="${id}" aria-pressed="${id==='map'}">${text}</button>`);
function selectPanel(id){
  document.body.dataset.pane=id;
  for(const el of $('#panes').children)el.setAttribute('aria-pressed',String(el.dataset.pane===id));
  if(narrow.matches)window.scrollTo(0,0);
}
$('#panes').onclick=e=>{if(e.target.dataset.pane)selectPanel(e.target.dataset.pane)};
let overview=false;
function sizeButton(){
  const fit=$('#fit');
  const zoom=document.body.classList.contains('zoom-map');
  fit.setAttribute('aria-pressed',String(narrow.matches?zoom:overview));
  fit.title=narrow.matches?tr('สลับขนาดแผนที่','Toggle map zoom'):tr('ดูทั้งโต๊ะ','Fit the whole table');
  fit.textContent=narrow.matches?(zoom?tr('ย่อแผนที่','Fit map'):tr('ขยาย','Zoom')):overview?tr('ขนาดเดิม','Actual size'):tr('ทั้งโต๊ะ','Full table');
}
narrow.addEventListener('change',()=>{
  document.body.classList.remove('overview','zoom-map');overview=false;sizeButton();fitTable();
});
sizeButton();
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
  if(narrow.matches){
    selectPanel('map');document.body.classList.toggle('zoom-map');sizeButton();return;
  }
  overview=!overview;
  document.body.classList.toggle('overview',overview);
  sizeButton();
  window.scrollTo(0,0);
  fitTable();
};
window.addEventListener('resize',fitTable);
function draw(){
  $('#start').disabled=!writable;
  $('#settings').disabled=!writable;
  drawTurn();board();drawScores();supply();drawTowers();drawMarket();drawMats();drawSeats();
  $('#log').innerHTML=historyEntries();$('#log').scrollTop=0;fitTable();
}
$('#journal h2').innerHTML=`${tr('บันทึกการเล่น','Move log')} <button id="showLog">${tr('ดูทั้งหมด','Show all')}</button>`;
$('#showLog').onclick=()=>V&&modal(tr('บันทึกการเล่น','Move log'),historyEntries(true));
document.addEventListener('click',e=>{
  const id=e.target.closest('[data-info]')?.dataset.info;
  if(id)showTile(id);
});
// Only the lock holder may save, run bots or send a native move. Other
// tabs follow persisted positions. No force-unlocking a tab mid-decision.
const lockName='lazanboard-aoi-turn';
const channel=typeof BroadcastChannel==='function' ? new BroadcastChannel(lockName) : null;
let releaseTurn,waitingFor,handback,syncing=false,dirty=false;
function watch(){
  writable=false;auto=true;clearTimeout(timer);
  if(D.open)D.close();
  $('#start').disabled=$('#undo').disabled=$('#settings').disabled=true;
  if(V)draw();
  else drawTurnViewer();
}
function drawTurnViewer(){
  $('#ask').textContent=tr('กำลังดูเกมที่เปิดอยู่อีกแท็บ','Watching the game in another tab');
  $('#controls').innerHTML=`<button class="primary" id="takeOver">${tr('เล่นในแท็บนี้','Play here')}</button>`;
  $('#takeOver').onclick=playHere;
}
async function syncViewer(){
  if(writable)return;
  dirty=true;
  if(syncing)return;
  syncing=true;
  try{
    while(dirty&&!writable){
      dirty=false;
      const saved=JSON.parse(localStorage.getItem(KEY));
      if(!saved?.options||!Array.isArray(saved.ids)){
        $('#ask').textContent=tr('รอแท็บหลักบันทึกเกมแรก','Waiting for the first save in the other tab');
        return;
      }
      const {ids,...settings}=saved;
      // On Mac the other tab shares the native server. Never restore over it.
      const snapshot=web ? await call('restore',{...settings.options,moves:ids.join(',')}) : await call('state');
      if(!dirty&&!writable){
        prefs=settings;human=new Set([prefs.seat]);V=snapshot;draw();
      }
    }
  }catch(e){
    drawTurnViewer();
    message(tr('เปิดเกมที่บันทึกไว้ไม่ได้ · ','Could not show the saved game · ')+e.message);
  }finally{syncing=false}
}
addEventListener('storage',e=>{if(e.key===KEY&&!writable)syncViewer()});
async function playHere(){
  if(writable||waitingFor)return;
  message('');
  const free=await navigator.locks.request(lockName,{ifAvailable:true},lock=>!!lock);
  if(free){location.reload();return}
  waitingFor=crypto.randomUUID();
  channel?.postMessage({request:waitingFor});
  const token=waitingFor;
  setTimeout(()=>{
    if(waitingFor!==token)return;
    waitingFor=null;
    message(tr('แท็บเดิมยังทำงานอยู่ รอให้จบตาหรือปิดแท็บเดิม แล้วกด “เล่นในแท็บนี้” อีกครั้ง','The other tab is busy. Finish the turn or close that tab, then choose Play here again.'));
  },4000);
}
if(channel)channel.onmessage=({data})=>{
  if(data?.released && data.released===waitingFor){waitingFor=null;location.reload();return}
  if(!data?.request||!writable||!releaseTurn||!V||!saveOK||busy||D.open)return;
  handback=data.request;
  watch();
  releaseTurn();
};
async function ready(){
  if(!navigator.locks){writable=true;return launch()}
  await navigator.locks.request(lockName,{ifAvailable:true},async lock=>{
    if(!lock){watch();await syncViewer();return}
    writable=true;
    const released=new Promise(resolve=>{releaseTurn=resolve});
    addEventListener('pagehide',()=>{writable=false;clearTimeout(timer);releaseTurn()},{once:true});
    await launch();
    await released;
  });
  if(handback)channel?.postMessage({released:handback});
}
addEventListener('pageshow',e=>{if(e.persisted)location.reload()});
ready();
