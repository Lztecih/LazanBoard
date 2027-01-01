// Shared by the draft, the player details dialog and the faction strip.
Object.assign(MORE,{
  blessed: tr('เริ่มที่ขั้น 1 ในทุกวิชา ตอนรับโบนัสวิทยาศาสตร์ท้ายรอบ ให้นับวิชานั้นเพิ่มอีก 3 ขั้น ระดับจริงไม่เปลี่ยน',
    'Start at level 1 in each discipline. When collecting a science bonus, count 3 extra levels in that discipline. Your marker stays put.'),
  felines: tr('ทุกครั้งที่หยิบแผ่นเมือง เลื่อนวิชารวม 3 ขั้น แบ่งได้ตามต้องการ แล้วรับหนังสือ 1 เล่ม',
    'Each time you take a City tile, advance 3 science levels, split however you like, and take 1 book.'),
  goblins: tr('เริ่มด้วยเครื่องมือเพิ่ม 1 ชิ้น ทุกครั้งที่ปรับพื้นที่ รับ 2 เหรียญต่อพลั่วที่ใช้',
    'Start with 1 extra tool. Gain 2 coins for each spade you use to terraform.'),
  illusionists: tr('จ่ายพลังน้อยลง 1 เม็ดทุกครั้งที่ใช้แอ็กชันพลังบนกระดานกลาง',
    'Pay 1 less power for each power action on the main board.'),
  inventors: tr('หลังทุกคนวางอาคารเริ่มต้นแล้ว เลือก Competency ฟรี 1 แผ่นและรับผลของแผ่นนั้น',
    'After everyone places their starting buildings, take a free Competency and resolve its effects.'),
  lizards: tr('ตอนเริ่มเกม เลือกขึ้นวิชารวม 2 ขั้น เมื่อหยิบแผ่นเมือง รับ 1 พลั่ว แล้วสร้าง Workshop ฟรีได้ 1 หลัง',
    'Choose 2 science levels during setup. Each City tile gives you 1 spade, then a chance to build a Workshop for free.'),
  moles: tr('ใช้เครื่องมือ 1 ชิ้นสร้างสะพานได้ แม้ข้ามพื้นดิน หรือจ่ายเพิ่ม 1 เครื่องมือเพื่อขุดอุโมงค์ข้าม 1 ช่อง ปลายทางต้องไม่ติดอาคารของคุณ ขุดแล้วได้ 2 VP บวกอีก 1 VP ต่อผู้เล่นทุกคน',
    'Spend 1 tool to build a bridge, even over land. To tunnel past one hex, pay 1 extra tool. The destination cannot touch your buildings. A tunnel scores 2 VP plus 1 VP per player.'),
  monks: tr('เริ่มด้วย University 1 หลังแทน Workshop 2 หลัง แล้วเลือก Competency 1 แผ่น',
    'Start with 1 University in place of your 2 Workshops, then take a Competency.'),
  navigators: tr('ในช่วงแอ็กชัน ทุกครั้งที่สร้าง Workshop ติดแม่น้ำ รับ 2 VP และ 1 เหรียญ',
    'During the action phase, gain 2 VP and 1 coin for each Workshop you build next to a river.'),
  omar: tr('เริ่มด้วย Workshop 2 หลังและ Tower 1 หลัง รับเพิ่ม 2 เหรียญและ 2 พลังทุกช่วงรายได้',
    'Start with 2 Workshops and a Tower. Collect 2 extra coins and 2 power each income phase.'),
  philosophers: tr('เมื่อหยิบ Competency รับหนังสือในวิชานั้นเพิ่ม 1 เล่ม แอ็กชันพิเศษให้เลือกหนังสือสีใดก็ได้ 1 เล่ม',
    'Each Competency gives you an extra book in its discipline. Use your special action to take 1 book of any color.'),
  psychics: tr('เริ่มด้วยเครื่องมือเพิ่ม 1 ชิ้น ใช้แอ็กชันพิเศษเพื่อรับ 5 พลัง แล้วเล่นต่อได้ทันที',
    'Start with 1 extra tool. Your special action gives you 5 power and lets you take another action immediately.')
});

const matSkills = {
  blessed: tr('นับเพิ่ม 3 ขั้นตอนรับโบนัสวิทยาศาสตร์','Count 3 extra levels for science bonuses'),
  felines: tr('แผ่นเมืองให้ 3 ขั้นวิชาและหนังสือ 1 เล่ม','City tile · 3 science levels and 1 book'),
  goblins: tr('ใช้พลั่วได้อันละ 2 เหรียญ','Gain 2 coins per spade used'),
  illusionists: tr('แอ็กชันพลังจ่ายน้อยลง 1 เม็ด','Power actions cost 1 less power'),
  inventors: tr('เริ่มด้วย Competency ฟรี 1 แผ่น','Start with a free Competency'),
  lizards: tr('แผ่นเมืองให้ 1 พลั่วและ Workshop ฟรี','City tile · 1 spade and a free Workshop'),
  moles: tr('ใช้ 1 เครื่องมือสร้างสะพานหรือขุดอุโมงค์','Spend 1 tool to bridge or tunnel'),
  monks: tr('เริ่มด้วย University และ Competency','Start with a University and a Competency'),
  navigators: tr('สร้าง Workshop ริมน้ำได้ 2 VP กับ 1 เหรียญ','Riverside Workshop · 2 VP and 1 coin'),
  omar: tr('รับเพิ่ม 2 เหรียญและ 2 พลังต่อรอบ','Income · 2 extra coins and 2 power'),
  philosophers: tr('หยิบ Competency ได้หนังสือเพิ่ม 1 เล่ม','Gain 1 extra book per Competency'),
  psychics: tr('รับ 5 พลังแล้วเล่นต่อได้ทันที','Gain 5 power and act again'),
  aristocrats: tr('สร้าง Palace หรือ University ได้เครื่องมือและพลั่ว','Palace or University · gain a tool and spades'),
  futurists: tr('เลือกรายได้ในรอบ 2, 4 และ 6','Choose income in rounds 2, 4 and 6'),
  libellas: tr('Competency 4 แผ่นแรกให้หนังสือ ขั้นวิชา และแผ่นพิเศษ','First 4 Competencies · extra book, level and tile'),
  mechas: tr('แอ็กชันหนังสือได้ 3 VP และขึ้นวิชา 1 ขั้น','Book action · 3 VP and 1 science level'),
  'river guards': tr('รับ 1 เครื่องมือต่อสะพานทุกช่วงรายได้','Income · 1 tool per bridge'),
  urbaneers: tr('ตั้งเมืองได้ 3 พลังและอัปเป็น Guild ฟรี','Found a city · 3 power and a free Guild upgrade')
};

// Compact personal boards. Only actions supplied by the engine can dispatch a move.
function drawMats() {
  const root = document.getElementById('mats');
  if (!root) return;
  const wheel = ['desert','plains','swamp','lake','forest','mountain','wasteland'];
  const face = (name='') => String(name || '').replace(/(^| |\-)\w/g,x=>x.toUpperCase());
  const esc = x => String(x).replace(/[&"<>]/g, c=>({'&':'&amp;','"':'&quot;','<':'&lt;','>':'&gt;'}[c]));
  const color = t => t ? css(t) || '#af7951' : '#8d8879';
  const radial = (n,r,draw) => Array.from({length:n},(_,i)=>{
    const a=i*2*Math.PI/n;
    return '<g transform="translate('+(Math.sin(a)*r).toFixed(2)+' '+(-Math.cos(a)*r).toFixed(2)+')">'+draw(i)+'</g>';
  }).join('');
  function compass(home){
    const offset = Math.max(0,wheel.indexOf(home));
    return '<svg viewBox="-50 -50 100 100" aria-hidden="true"><circle r="48" fill="#392115" stroke="#c5a461" stroke-width="2"/><circle r="44" fill="#69502c" stroke="#2a1409"/><circle r="32" stroke="#deb16d" fill="none"/>'+radial(7,32,i=>{
      const t=wheel[(offset+i)%wheel.length];
      return '<circle cy="1.8" r="13" fill="#24180d"/><circle r="12" fill="'+color(t)+'" stroke="'+(!i?'#fffbd7':'#ccb577')+'" stroke-width="'+(!i?2:1)+'"/><path d="M-10 4Q-3 -5 1 0T10 4A11 11 0 0 1 -10 4" fill="#1c0000" opacity=".28"/><path d="M-8 -4Q-4 -11 3 -9" fill="none" stroke="#fff7bc" stroke-width="1.8" opacity=".6"/>';
    })+'<circle r="15" fill="#271911" stroke="#dfb263"/><path fill="#e0b460" d="M0 -14L3 -3L12 0L3 3L0 12L-3 3L-12 0L-3 -3Z"/><circle r="3" fill="#6f4120"/></svg>';
  }
  function bowl(n,k){
    return '<svg viewBox="-30 -30 60 60" aria-hidden="true"><circle r="28" fill="#a8659e" stroke="#d6b68a"/><circle r="26" fill="#4b194a" stroke="#240925"/>'+radial(n,21,()=>'<circle r="4.4" fill="#210928"/><circle cy="-1" r="3.8" fill="#b565c8" stroke="#f0abdb" stroke-width=".6"/>')+'<circle r="15" fill="#2d112b" stroke="#bd87ab" stroke-width=".7"/><text fill="#f9d198" y="-3" font-size="8" text-anchor="middle">'+['I','II','III'][k]+'</text><text fill="#fff" y="10" font-weight="bold" font-size="14" text-anchor="middle">'+n+'</text></svg>';
  }
  const supply = [['palace',1,'วัง'],['university',1,'มหาวิทยาลัย'],['school',3,'โรงเรียน'],['guild',4,'สมาคม'],['workshop',9,'โรงงาน']];
  // Use display order only here. All engine lookups, portraits and clicks use the original seat.
  const players = V?.state?.players || [];
  const order = V?.state?.order ?? players.map((_,q)=>q);
  const seats = [...order.filter(q=>human.has(q)), ...order.filter(q=>!human.has(q))];
  root.innerHTML=seats.map(q=>{
    const p=players[q], mine=human.has(q), turn=V.who===q;
    const legal = new Set(!auto && !busy && turn && isMine() ? (V.legal||[]).map(a=>a.name) : []);
    function area(cls, label, body, name, info) {
      const enabled=legal.has(name);
      if(enabled && cls!=='coin'){
        const action=th(name);
        if(action && action!==label)label+=' · '+action;
      }
      const attrs=' class="pm-'+cls+'" title="'+esc(label)+'" aria-label="'+esc(label)+'"';
      if(!enabled&&!info)return '<span'+attrs+' role="img">'+body+'</span>';
      const target=enabled?'data-move="'+esc(name)+'"':'data-info="'+esc(info)+'"';
      return '<button type="button" aria-haspopup="dialog" '+target+attrs+'>'+body+'</button>';
    }
    const rows=supply.map(([kind,total,thai])=>{
      const used=Object.values(p.buildings||{}).filter(b=>b===kind).length;
      const choices=[...legal].filter(s=>/ [A-I][0-9]+$/.test(s) && (s.startsWith(kind+' ') || (kind==='workshop' && s.startsWith('build '))));
      const move=choices.length===1?choices[0]:undefined;
      const icons=Array.from({length:total},(_,i)=>'<svg viewBox="-14 -15 28 29" aria-hidden="true"><path d="'+SHAPE[kind]+'" fill="'+(i<used?'#2d1a11':'currentColor')+'" opacity="'+(i < used ? 0.49 : 1)+'" stroke="#ffeaca" stroke-width="1.2"/></svg>').join('');
      const stock=tr(`${thai}เหลือ ${total-used} จาก ${total}`,`${face(kind)} · ${total-used} of ${total} left`);
      return area('stock',stock,icons,move);
    }).join('');
    const item=t=>area('tile',t.toUpperCase()+' · '+about(t),'<b>'+esc(t.toUpperCase())+'</b>','special '+t,t);
    const inv=Array.from({length:3},(_,i)=>p.innovations?.[i]?item(p.innovations[i]):'<span class="pm-slot" aria-hidden="true">✦</span>').join('');
    const faction=face(p.faction)||tr('เลือกเผ่า','Choose a faction');
    const action=legal.has('moles bridge')?'moles bridge':legal.has('tunnel')?'tunnel':'special '+p.faction;
    const actionName=action==='moles bridge'?tr('สร้างสะพาน','Build bridge'):action==='tunnel'?tr('ขุดอุโมงค์','Tunnel'):tr('ใช้สกิล','Use ability');
    const palace=p.palace?'P'+p.palace:tr('วัง','Palace');
    const badge=area('tile',p.palace?'Palace '+p.palace+' · '+PAL[p.palace]:tr('ยังไม่มีแผ่นวัง','No Palace tile yet'),palace,legal.has('flight')?'flight':'special palace '+p.palace,p.palace&&'PL'+p.palace);
    const courses=p.competencies||[];
    const active=courses.filter(id=>legal.has('special '+id));
    const courseRow=courses.length<=2?courses.map(item).join(''):active.length?active.map(item).join(''):area('tile',courses.join(', '),'C × '+courses.length);
    // Reading an effect must remain possible even when its matching tile is playable.
    const read=tr('ดูรายละเอียด','View details');
    const skill=matSkills[p.faction];
    const skillLine=skill?'<button type="button" class="pm-skill" aria-haspopup="dialog" title="'+esc(MORE[p.faction])+'"><b>'+esc(faction)+'</b> '+esc(skill)+'<span aria-hidden="true"> ›</span></button>':'';
    const infoLine=(id,label,effect)=>{
      const description=[read,label,effect].join(' · ');
      return '<button type="button" data-info="'+esc(id)+'" aria-haspopup="dialog" aria-label="'+esc(description)+'"><b>'+esc(label)+'</b> '+esc(effect)+'</button>';
    };
    const effects=skillLine+
      (p.palace?infoLine('PL'+p.palace,tr('วัง ','Palace ')+p.palace,briefTile('PL'+p.palace)):'')+
      (p.bonus?infoLine(p.bonus,tr('โบนัส ','Bonus ')+p.bonus.toUpperCase(),briefTile(p.bonus)):'')+
      [...(p.innovations||[]),...courses].map(id=>infoLine(id,id,briefTile(id))).join('')+
      (p.cities||[]).map(id=>infoLine(id,id,T[id])).join('');
    const sailing=[tr('ระดับการเดินเรือ ','Sailing level ')+p.sail,
      p.competencies?.includes('C16') && tr('ระยะเพิ่ม 1 จาก C16','+1 range from C16'),
      p.bonus==='a' && tr('ระยะเพิ่ม 1 ในช่วงแอ็กชัน','+1 range during the action phase')].filter(Boolean).join(' · ');
    const cost=3-p.terra;
    const digging=tr(`ใช้ ${cost} เครื่องมือต่อพลั่ว`,`${cost} ${cost===1?'tool':'tools'} per spade`);
    const bowlLabel=(n,k)=>tr(`ถ้วยพลัง ${k+1} มี ${n} เม็ด`,`Power bowl ${k+1} · ${n} ${n===1?'token':'tokens'}`);
    const ship='<svg viewBox="0 0 32 26"><path d="M4 16H30L25 22H9Z M15 1V14H3Z M17 4L26 14H17Z" fill="#cce2e7"/><path d="M1 24Q6 22 12 24T24 24L31 23" stroke="#79c2dc" fill="none"/></svg>';
    const dig='<svg viewBox="0 0 32 26"><path d="M21 1H29L26 7H23L14 17L17 21L6 25L3 22L6 11L11 15L21 5Z" fill="#f2d5a7"/></svg>';
    const owner=mine?tr('คุณ','You'):'AI';
    const name=[face(p.display),faction].filter(Boolean).join(' · ');
    const title=[owner,tr('ที่นั่ง ','Seat ')+(q+1),name].join(' · ');
    const status=p.passed?tr('ผ่านแล้ว','Passed'):turn?tr('กำลังเล่น','Playing'):'';
    const details=[tr('ดูรายละเอียดผู้เล่น','View player details'),title,status,p.vp+' VP'].filter(Boolean).join(' · ');
    return '<article data-seat="'+q+'" aria-label="'+esc(title)+'" style="--pm-ink:'+color(p.display)+'" class="pm-board'+(mine?' pm-mine':'')+(turn?' pm-now':'')+'">'+
      '<div class="pm-layout"><button class="pm-label" type="button" aria-haspopup="dialog" title="'+esc(details)+'" aria-label="'+esc(details)+'"><i>'+(q+1)+'</i><span>'+owner+'</span><strong>'+esc(name)+'</strong><b>'+(p.passed?tr('ผ่าน · ','Passed · '):'')+p.vp+' ★</b></button>'+
      '<div class="pm-terrain">'+compass(p.display)+'<div>'+area('track',sailing,ship+p.sail,'sail')+area('track',digging,dig+cost,'terra')+'</div></div>'+
      area('portrait',faction,'<span style="background-position:'+(q%2*100)+'% '+(Math.floor(q%4/2)*100)+'%"></span>'+(legal.has(action)?'<b>'+actionName+'</b>':''),action)+
      '<div class="pm-reserve">'+rows+'</div><div class="pm-bowls">'+(p.bowls||[]).map((n,k)=>area('bowl',bowlLabel(n,k),bowl(n,k))).join('')+
      (legal.has('convert power coin')?area('coin',tr('แลก 1 พลังเป็น 1 เหรียญ','Trade 1 power for 1 coin'),'1 → 🪙','convert power coin'):'')+'</div>'+
      '<div class="pm-rack"><div>'+badge+(p.bonus?item(p.bonus):'')+'</div>'+inv+'<div>'+courseRow+'</div></div></div>'+
      (effects?'<div class="pm-effects">'+effects+'</div>':'')+'</article>';
  }).join('');
  root.onclick=e=>{
    const mat=e.target.closest('[data-seat]');
    if(!mat || e.target.closest('[data-info]'))return;
    if(e.target.closest('.pm-skill')){
      const id=players[Number(mat.dataset.seat)].faction;
      return explain(face(id),esc(MORE[id]));
    }
    const move=e.target.closest('[data-move]')?.dataset.move;
    if(move) {
      if (!auto && V.who===Number(mat.dataset.seat) && available(move)) window.chooseByName(move);
    }
    else window.playerDetails(Number(mat.dataset.seat));
  };
}
