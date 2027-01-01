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
  root.innerHTML=(V?.state?.players||[]).map((p,q)=>{
    const legal = new Set(!auto && human.has(q) && V.who===q ? (V.legal||[]).map(a=>a.name) : []);
    function area(cls, label, body, name) {
      const enabled=legal.has(name);
      const tag=enabled?'button':'span';
      return '<'+tag+' class="pm-'+cls+'" title="'+esc(label)+'"'+(enabled?' type="button" aria-label="'+esc(label)+'" data-move="'+esc(name)+'"':'')+'>'+body+'</'+tag+'>';
    }
    const rows=supply.map(([kind,total,th])=>{
      const used=Object.values(p.buildings||{}).filter(b=>b===kind).length;
      const choices=[...legal].filter(s=>/ [A-I][0-9]+$/.test(s) && (s.startsWith(kind+' ') || (kind==='workshop' && s.startsWith('build '))));
      const move=choices.length===1?choices[0]:undefined;
      const icons=Array.from({length:total},(_,i)=>'<svg viewBox="-14 -15 28 29" aria-hidden="true"><path d="'+SHAPE[kind]+'" fill="'+(i<used?'#2d1a11':'currentColor')+'" opacity="'+(i < used ? 0.49 : 1)+'" stroke="#ffeaca" stroke-width="1.2"/></svg>').join('');
      return area('stock',th+' เหลือ '+(total-used)+' จาก '+total+(move?' · '+move:''),icons,move);
    }).join('');
    const item=t=>area('tile',T[t]||t,'<b>'+esc(t)+'</b>','special '+t);
    const inv=Array.from({length:3},(_,i)=>p.innovations?.[i]?item(p.innovations[i]):'<span class="pm-slot">✦</span>').join('');
    const faction=face(p.faction)||'เลือกเผ่า';
    const action=legal.has('moles bridge')?'moles bridge':'special '+p.faction;
    const palace=p.palace?'P'+p.palace:'วัง';
    const badge=area('tile',p.palace?PAL[p.palace]:'ยังไม่มีแผ่นวัง',palace,legal.has('flight')?'flight':'special palace '+p.palace);
    const ship='<svg viewBox="0 0 32 26"><path d="M4 16H30L25 22H9Z M15 1V14H3Z M17 4L26 14H17Z" fill="#cce2e7"/><path d="M1 24Q6 22 12 24T24 24L31 23" stroke="#79c2dc" fill="none"/></svg>';
    const dig='<svg viewBox="0 0 32 26"><path d="M21 1H29L26 7H23L14 17L17 21L6 25L3 22L6 11L11 15L21 5Z" fill="#f2d5a7"/></svg>';
    return '<article data-seat="'+q+'" style="--pm-ink:'+color(p.display)+'" class="pm-board'+(V.who===q?' pm-now':'')+'">'+
      '<button class="pm-label" type="button" title="ดูรายละเอียดผู้เล่น"><i>'+(q+1)+'</i><strong>'+esc([face(p.display),faction].filter(Boolean).join(' · '))+'</strong><b>'+(p.passed?'ผ่าน · ':'')+p.vp+' ★</b></button>'+
      '<div class="pm-terrain">'+compass(p.display)+'<div>'+area('track','ระดับการเดินเรือ '+p.sail+(p.competencies?.includes('C16')?' · ระยะเพิ่ม 1 จาก C16':'')+(p.bonus==='a'?' · ระยะเพิ่ม 1 ในช่วงแอ็กชัน':''),ship+p.sail,'sail')+area('track','ใช้ '+(3-p.terra)+' เครื่องมือต่อพลั่ว',dig+(3-p.terra),'terra')+'</div></div>'+
      area('portrait',faction,'<span style="background-position:'+(q%2*100)+'% '+(Math.floor(q%4/2)*100)+'%"></span>',action)+
      '<div class="pm-reserve">'+rows+'</div><div class="pm-bowls">'+(p.bowls||[]).map((n,k)=>area('bowl','ถ้วยพลัง '+(k+1)+' มี '+n+' เม็ด',bowl(n,k))).join('')+
      (legal.has('convert power coin')?area('coin','แลก 1 พลังเป็น 1 เหรียญ','1 → 🪙','convert power coin'):'')+'</div>'+
      '<div class="pm-rack"><div>'+badge+(p.bonus?item(p.bonus):'')+'</div>'+inv+'<div>'+(p.competencies||[]).map(item).join('')+'</div></div></article>';
  }).join('');
  root.onclick=e=>{
    const mat=e.target.closest('[data-seat]');
    if(!mat) return;
    const move=e.target.closest('[data-move]')?.dataset.move;
    if(move) {
      if (!busy && !auto && human.has(V.who) && V.who===Number(mat.dataset.seat) && V.legal.some(a=>a.name===move)) window.chooseByName(move);
    }
    else window.playerDetails(Number(mat.dataset.seat));
  };
}
