// The atlas is drawn directly from the table state. Keep engine coordinates for
// actions and use the printed coordinates only on the surface of the map.
(() => {
  'use strict';
  const edge = '0,-27.4 23.55,-13.7 23.55,13.7 0,27.4 -23.55,13.7 -23.55,-13.7';
  const land = {
    forest: ['#8eb75a','#487e48','#235544'],
    plains: ['#e3ad66','#b77841','#82522e'],
    desert: ['#ffea90','#f8cd57','#db9333'],
    mountain: ['#dce2db','#a8b9b9','#7b9098'],
    wasteland: ['#f3905c','#d9603c','#a5372b'],
    swamp: ['#577581','#334c5b','#223143'],
    lake: ['#80cede','#3e9dc5','#276aab']
  };
  const gradients = { ...land, sea:['#0e5769','#217f88','#0c5b70'] };
  const defs = `
    <style>
    #board .atlas { display:block;width:100%;height:auto;isolation:isolate;user-select:none }
    #board .atlas .hex {stroke:none;fill:transparent}
    #board .atlas .can, #board .atlas .crossing {cursor:pointer;outline:none;touch-action:manipulation}
    #board .atlas .hex.can {stroke:#74eaff;stroke-width:1.9;stroke-linejoin:round}
    #board .atlas .hex.can:is(:hover,:focus-visible,.spotlight) {fill:#fbffff38;stroke:white;stroke-width:3}
    #board .atlas .crossing:is(:hover,:focus-visible,.spotlight) .slat {stroke:#fff;stroke-width:8}
    #board .atlas .stamp {font:bold 8.7px/1 system-ui,sans-serif;fill:#fffdf6;paint-order:stroke;stroke:#243736;stroke-opacity:.84;stroke-width:2.1;stroke-linejoin:round;text-anchor:middle}
    </style>
    <defs>
    ${Object.entries(gradients).map(([id,c])=>`<linearGradient id="map-${id}" x1=".24" y1="0" x2=".69" y2="1">
      <stop stop-color="${c[0]}"/><stop offset=".56" stop-color="${c[1]}"/><stop offset="1" stop-color="${c[2]}"/>
    </linearGradient>`).join('')}
    <pattern id="map-ripples" patternUnits="userSpaceOnUse" width="125" height="77" patternTransform="rotate(-8)">
      <g fill="none" stroke-linecap="round" stroke="#a2f2e8" opacity=".32">
        <path d="M7 9q7 3 14 0t13 0m-20 3q5 1 9 0M92 38q5 3 10 0t10 0M71 20q5 2 10 0M35 62q7-4 14 0t13 0m-25 4q4-2 8 0"/>
        <path stroke-width=".6" d="M6 45q4-1 9 0t8 0M86 65q7-3 14 0t15 0M38 26q6-2 11 0t11 0M6 64h4M109 13h8M58 45h4"/>
      </g>
      <path fill="#d5fff5" opacity=".43" d="M67 5h1v1h-1zM15 52h1v1h-1zM29 34h1v1h-1zM93 50h2v1h-2zM62 70h1v1h-1z"/>
    </pattern>
    <pattern id="map-grain" patternUnits="userSpaceOnUse" width="31" height="23">
      <path fill="#fef5bb" opacity=".20" d="M3 2h1v1H3zM9 7h.65v.65H9zM2 14h1v1H2zM27 13h.9v.9H27zM17 17h.7v.7H17zM24 21h.7v.7H24zM19 7h1v1H19zM12 19h1v1H12z"/>
      <path fill="#32250b" opacity=".15" d="M4 6h1v1H4zM15 21h1v1H15zM19 2h1v1H19zM21 14h1v1H21zM24 8h.8v.8H24zM6 13h1v1H6zM4 21h.8v.8H4zM11 17h.8v.8H11z"/>
    </pattern>
    <polygon id="map-hex" points="${edge}"/>
    <clipPath id="map-clip"><polygon points="${edge}"/></clipPath>
    <g id="map-spruce">
      <ellipse cx="1" cy="1" rx="5" ry="2.3" fill="#103f34" opacity=".6"/>
      <path d="M0 1V-5" stroke="#704b30" stroke-width="1.7"/>
      <path d="M0-18L-4-10l1.8-.5-3.5 5 2.7-.4-4 4.4L0-3l6.4 1.5-3.5-5 2.3.8-3.6-5L4-9.5Z" fill="#123f37"/>
      <path d="M0-18L-4-10l1.8-.5-3.5 5 2.7-.4-4 4.4L0-5Z" fill="#5fa04d"/>
      <path d="M0-18L-4-10l4-2-4.5 5.4 4.3-1.6-5 4.9" fill="#9bb84e"/>
    </g>
    <g id="map-fir">
      <path d="M-25 4Q-7-5 5 0T28-6V30H-25" fill="#406f36"/>
      <path d="M-24 9Q-7-1 9 7T24 5V30H-24" fill="#245940"/>
      <use href="#map-spruce" transform="translate(-14 -1) scale(.72)"/>
      <use href="#map-spruce" transform="translate(10 -3) scale(.8)"/>
      <use href="#map-spruce" transform="translate(-5 3)"/>
      <use href="#map-spruce" transform="translate(15 9) scale(.94)"/>
      <use href="#map-spruce" transform="translate(-13 11) scale(.88)"/>
      <use href="#map-spruce" transform="translate(2 14) scale(1.24)"/>
      <path d="M-12 16l3-2 1 2m11 4 3-3 2 1" stroke="#b6cc6f" stroke-width=".8" fill="none"/>
    </g>
    <g id="map-fields">
      <path fill="#96542c" d="M-24-9L-8-17 26 0 24 15-24 32Z"/>
      <path fill="#cd8a4c" d="M-26 6L-3-5 17 5-9 20-26 18Z"/>
      <path fill="#9f6430" d="M-26-4L-4 6-26 16Z"/>
      <path d="M-24 0l12 6-10 5m-1-8 7 3-6 2m5-15 8 4m-5-6 8 4m-5-6 8 4" fill="none" stroke="#ffc275" stroke-width="1.2"/>
      <path fill="#ab713b" d="M-15 19L10 7l18 8-21 14-19-5Z"/>
      <path fill="none" d="M-6 27L20 13M-12 23L16 9M-16 20L11 7M-6 5L3 0M-3 7L6 2M0 9L9 4M-9 3L0-2" stroke="#f6be72" stroke-width="1.5"/>
      <path d="M-24-6L18 14M-14 15L24-4" stroke="#654422" stroke-width="2" fill="none"/>
      <path d="M-24-7L18 13M-14 14L24-5" stroke="#f4c885" stroke-width=".85" fill="none"/>
      <path d="M8-7l3-5 2 6-1 2-4-1zM13-5l3-4 2 5-2 2z" fill="#546439"/>
    </g>
    <g id="map-dunes">
      <path d="M-25 1Q-9-14 1-9T25-6V30H-25Z" fill="#f7bd45"/>
      <path d="M-24 1Q-9-14 1-9Q-9-8-14 1Z" fill="#d08b35"/>
      <path d="M-26 5Q-10 10 4 0T25 1V27H-26Z" fill="#ffe588"/>
      <path d="M4 0Q13-6 17-4Q13 0 9 6L-3 9-18 6Q-8 8 4 0Z" fill="#eb9d33"/>
      <path d="M-26 17Q-9 4 2 8T27 4V25H-26Z" fill="#faca4e"/>
      <path d="M-22 15Q-10 6 1 8Q-9 11-12 19Z" fill="#c57f31"/>
      <path d="M-21 2Q-12-10-3-10M-10 5Q-2 5 6-1T20-4M-15 12Q-7 5 3 9T22 7M-7 18Q0 15 8 17" stroke="#fff1a8" stroke-width="1.2" fill="none"/>
    </g>
    <g id="map-peaks">
      <path d="M-24 8L-15-8-10-2 0-13 14 3 20-7 25 3V23H-24Z" fill="#7e9096"/>
      <path fill="#dfe5df" d="M-24 8L-15-8-17 1-13 1-20 7ZM9 9L19-7 17 3 13 7Z"/>
      <path d="M-24 14L-14 4-9 1 0-14 7-4 10-6 21 12 7 21-7 21Z" fill="#596e7d"/>
      <path d="M-24 14L-14 4-9 1 0-14-3-1 0 3-11 14ZM-4 14L9-6 7 5 10 7 4 15Z" fill="#c2d3d6"/>
      <path d="M-11 5L0-14 6-4 2-5 0-3-2-6-4-2-5-4ZM2 5L10-7 16 4 12 1 10 2 9-1Z" fill="#fffef1"/>
      <path fill="#354f61" d="M-18 18L-8 11-6 12 0 8-4 14 5 11 11 6 9 11 15 7 18 13 6 19 3 17-3 20Z"/>
      <path d="M-12 17L-7 14-5 15M7 14l5-3" stroke="#dfe9df" stroke-width=".9" fill="none"/>
    </g>
    <g id="map-cliffs">
      <path d="M-26-5L-14-7-3-1 1-10 11-10 13-3 21-6 26-2V20H-26Z" fill="#9b422d"/>
      <path d="M-15-6L-11-7-10 1-6 5-8 7-15 4ZM2-7L8-7 5-2 10 7 2 6Z" fill="#d96a42"/>
      <path d="M-25 14L-12 5-10-2-6-6 0-6 2 4 5 9 7 8 11-3 18-3 20 6 26 8 25 26-25 28Z" fill="#7b3129"/>
      <path d="M-20 14L-11 5-9-3-3-4-7 6-4 11ZM5 10L11-3 14-2 12 6 17 9Z" fill="#e47345"/>
      <path d="M-25 17L-15 10-8 10 1 14 4 12 17 10 24 13V28H-25Z" fill="#bc4930"/>
      <path d="M-17-7L-11-8M1-10L11-10M-10-3L-7-6-1-6M11-3H18M-13 5l6-1M-10 15l4-1M9 16l4-1" stroke="#ffae6e" stroke-width="1.55" fill="none"/>
    </g>
    <g id="map-marsh">
      <path d="M-26-5L-19-9-15-5-9-10-4-4 3-7 8-3 17-12 20-5 25-7V25H-26Z" fill="#344753"/>
      <path d="M-20 1L-10-4 0 0 9-2 22 2-8 22Z" fill="#527681"/>
      <path d="M-26 7Q-15 2 2 6T26 0V27H-26Z" fill="#263843"/>
      <path d="M-23-1L-12 2-16-3-13-2-13-9-11-3-7-6-10-1-2 1-18 4ZM4 8L12 5 8 0 13 3 16-9 16 3 21-1 17 5 24 5 25 10Z" fill="#182b35"/>
      <path d="M-16 11h10m-6 2h5M1 4h6m-11-2H9m-2 13h6" stroke="#8ba6a1" fill="none" stroke-linecap="round"/>
      <path d="M-7 18Q1 12 14 15L6 21H-7Z" fill="#506465"/>
      <path d="M-1 13L-6 6-1 9 1 4 1 11 6 8 3 13Z" fill="#14232c"/>
    </g>
    <g id="map-lagoon">
      <path d="M-25-4Q-17-9-6-7T26-9V14L12 22-12 20-25 12Z" fill="#2676b0"/>
      <path d="M-25 5Q-15-1-6 4T10 4 25 0V24H-25Z" fill="#368fc4"/>
      <path d="M-25 12Q-11 7-4 12T25 8V30H-25Z" fill="#256ca5"/>
      <g fill="none" stroke-linecap="round">
        <path d="M-21-5L-15-7-11-6M-7 0Q-2-3 3 0T14 0M-23 5Q-14 0-6 4M1 11Q8 13 16 9" stroke="#aff8fa" stroke-width="1.2"/>
        <path d="M-20 9h6m4-17H4M14-4h4m-27 17h9m-5 3h5M8 4h13" stroke="#6acadb" stroke-width="1.3"/>
      </g>
      <path fill="#f6ffef" d="M8-10L9-6 12-5 9-4 8-1 7-4 4-5 7-6ZM-8 4L-7 6-5 7-7 8-8 10-9 8-11 7-9 6Z"/>
    </g>
    </defs>`;
  const motif = {forest:'fir',plains:'fields',desert:'dunes',swamp:'marsh',mountain:'peaks',wasteland:'cliffs',lake:'lagoon'};
  const terrainNames=tr(
    {forest:'ป่า',plains:'ที่ราบ',desert:'ทะเลทราย',swamp:'หนองน้ำ',mountain:'ภูเขา',wasteland:'แดนรกร้าง',lake:'ทะเลสาบ',river:'แม่น้ำ'},
    {forest:'Forest',plains:'Plains',desert:'Desert',swamp:'Swamp',mountain:'Mountain',wasteland:'Wasteland',lake:'Lake',river:'River'}
  );
  const buildings=tr(
    {workshop:'โรงงาน',guild:'สมาคม',school:'โรงเรียน',university:'มหาวิทยาลัย',palace:'วัง',tower:'หอคอย',monument:'อนุสาวรีย์'},
    {workshop:'Workshop',guild:'Guild',school:'School',university:'University',palace:'Palace',tower:'Tower',monument:'Monument'}
  );
  function buildingName(type){
    const [kind,neutral]=type.split(' ');
    const name=buildings[kind]||kind;
    return neutral==='neutral'?tr(name+'กลาง','Neutral '+name):name;
  }
  const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
  const translated = (x,y,content) => `<g transform="translate(${x} ${y})">${content}</g>`;
  const button = label => `tabindex="0" role="button" aria-label="${esc(label)}"`;
  const shadow = '<use href="#map-hex" y="2.4" fill="#132c31" stroke="#123944" stroke-width="2.5"/>';
  const frame = '<use href="#map-hex" fill="none" stroke="#fff1cb" stroke-width="1.3"/>';
  const coast = '<use href="#map-hex" fill="#68c3ba" stroke="#98e4d2" opacity=".57" stroke-width="6"/>';
  function island(t,seed) {
    const scale = 1+(seed%5)*.025, turn=seed%2 ? -1:1;
    return `<use href="#map-hex" fill="url(#map-${t})"/>
      <g clip-path="url(#map-clip)"><use href="#map-${motif[t]}" transform="translate(0 ${seed%4-2}) scale(${turn*scale} ${scale})"/>
        <path d="M-25-16L0-30 25-16V-11L0-24-25-11Z" fill="#fff" opacity=".23"/>
        <path d="M-25 11L0 24 25 11V17L0 30-25 17Z" fill="#281e13" opacity=".29"/>
      </g>${frame}`;
  }
  const carvings={
    workshop:'M-4 4v-6l4-3 4 3v6M-1 4V1h2v3', guild:'M-7 4V0h3v4M0 4V0h3v4M6 4V0h2',
    school:'M-7-3l7 2 7-2v7L0 6l-7-2ZM0-1v7', university:'M-8 4v-7l8-4 8 4v7M-8-3H8',
    palace:'M-8 4V-1M8 4V-1M-3 5V2A3 3 0 0 1 3 2V5',
    tower:'M-3-6H3M-1 3V0H1V3', monument:'M0-6L-4 4H4Z'
  };
  function piece(q,k,annex,city) {
    const path = SHAPE[k.split(' ')[0]] || SHAPE.workshop, paint=k.includes('neutral')?'#fff8e6':color(q);
    return `<g transform="translate(0 2.4)" stroke-linejoin="round">
      ${city ? '<circle r="17.7" fill="none" stroke="#3d3023" stroke-width="3.2"/><circle r="17.7" fill="none" stroke="#ffda6d" stroke-width="2.6" stroke-dasharray="5 2"/>':''}
      <path d="${path}" transform="translate(0 2)" fill="#182c31" stroke="#17292e" stroke-width="3"/>
      <path d="${path}" fill="${paint}" stroke="${color(q)}" stroke-width="4"/>
      <path d="${path}" fill="none" stroke="#fff9dc" stroke-width="2.5"/>
      <path d="${path}" fill="${paint}" stroke="#222528" stroke-width=".8"/>
      <path d="${carvings[k.split(' ')[0]] || ''}" fill="#000" stroke="#fff" stroke-width=".9" opacity=".38"/>
      ${annex?'<circle cx="9" cy="8" r="4.6" fill="#fff5de" stroke="#322e21"/><path d="M9 5V11M6 8H12" stroke="#392b1e" stroke-width="2"/>':''}
    </g>`;
  }
  function span(a,z,paint,action) {
    const [x,y]=pos(a),[u,v]=pos(z), angle=Math.atan2(v-y,u-x)*180/Math.PI;
    // The click target is the middle of the crossing, never either building.
    const length=Math.max(11,Math.hypot(u-x,v-y)-(action?35:25));
    const line=(c,w,cls='')=>`<path class="${cls}" d="M${-length/2} 0h${length}" stroke="${c}" stroke-width="${w}" stroke-linecap="round"/>`;
    const title=action?th(action.name):displayHex(a)+' – '+displayHex(z);
    const control=action?`class="crossing" data-id="${action.id}" ${button(title)}`:'pointer-events="none"';
    return translated((x+u)/2,(y+v)/2,`
      <g transform="rotate(${angle.toFixed(3)})" ${control}><title>${esc(title)}</title>
        ${action?`<rect x="${-length/2-3}" y="-12" width="${length+6}" height="24" rx="5" fill="transparent" pointer-events="all"/>`:''}
        ${line('#0a2130',action?13:9)}${line(action?'#1370cd':'#ffe1a4',action?11:7)}
        ${line(paint,action?7:5,'slat')}
        ${action?'':`<path d="M${-length/2} 0h${length}" stroke="#15252d" stroke-width="5" stroke-dasharray=".8 4" opacity=".42"/>`}
      </g>`);
  }
  function bind(el,doIt) {
    const activate=ev=>{ if(!busy && !auto && human.has(V.who))doIt(ev); };
    el.onclick=activate;
    el.onkeydown=ev=>{
      if(ev.key!=='Enter' && ev.key!==' ')return;
      ev.preventDefault();
      if(ev.repeat)return;
      const rect=el.getBoundingClientRect();
      const x=rect.left+rect.width/2, y=rect.top+rect.height/2;
      activate({currentTarget:el,target:el,pageX:x+scrollX,pageY:y+scrollY,clientX:x,clientY:y,
        preventDefault:()=>ev.preventDefault(),stopPropagation:()=>ev.stopPropagation()});
    };
  }

  // Each surface keeps its own last rendered snapshot. The controller replaces
  // prefs on a new game or restore, even when replaying the very same opening.
  function trackChanges(){
    let last,table;
    return ()=>{
      const settings=typeof prefs==='undefined'?null:prefs;
      const previous=last, sameTable=table===settings;
      last=V;
      table=settings;
      if(!previous || !sameTable || previous.setup.side!==V.setup.side ||
         previous.state.players.length!==V.state.players.length ||
         !previous.ids || V.ids?.length!==previous.ids.length+1 ||
         !previous.ids.every((id,i)=>id===V.ids[i]) || !window.Element?.prototype.animate ||
         window.matchMedia?.('(prefers-reduced-motion: reduce)').matches)return null;
      return previous.state;
    };
  }
  const previousMove=trackChanges();
  // Animate a new group inside the map translation, never the input target.
  const landing=body=>`<g class="landing">${body}</g>`;
  function animateLandings(root){
    for(const el of root.querySelectorAll('.landing')){
      el.animate([
        {transform:'translateY(-8px) scale(.88)',opacity:.42},
        {transform:'translateY(1px) scale(1.03)',opacity:1,offset:.72},
        {transform:'none',opacity:1}
      ],{duration:245,easing:'ease-out'});
    }
  }

  window.board = function renderAtlas() {
    const S=V.state, rows=MAPS[V.setup.side], host=document.getElementById('board');
    const prev=previousMove();
    const own={}, held={}, can={}, mine=human.has(V.who) && !auto;
    S.players.forEach((p,q)=>{
      for(const h of Object.keys(p.buildings))own[h]=[q,p.buildings[h]];
      for(const h of p.projections||[])held[h]=q;
    });
    if(mine)for(const a of V.legal){
      const h=hexOf(a.name);
      if(h)(can[h] ||= []).push(a);
    }
    let shores='', shadows='', islands='', spans='', pieces='', stamps='', hits='';
    rows.forEach((row,r)=>[...row].forEach((ch,c)=>{
      if(ch==='X')return;
      const h=String.fromCharCode(65+r)+c, [x,y]=pos(h);
      const t=S.terrain[h] || LET[ch], place=s=>translated(x,y,s);
      if(t){
        shores+=place(coast);
        shadows+=place(shadow);
        const seed=(91*r + 137*c + 19*r*c) % 41;
        const old=prev && (prev.terrain[h] || LET[ch]);
        const fade=old && old!==t ? `<g class="old-terrain" opacity="0">${island(old,seed)}</g>` : '';
        islands+=place(island(t,seed)+fade);
      } else if(!can[h] && !own[h])return;
      const label=displayHex(h)||h, city=S.in_city.includes(h), annex=S.annexed.includes(h);
      if(own[h]){
        const [q,kind]=own[h], token=piece(q,kind,annex,city);
        const changed=prev && (prev.players[q].buildings[h]!==kind || (annex && !prev.annexed.includes(h)));
        pieces+=place(changed?landing(token):token);
      }
      if(h in held){
        const q=held[h];
        const token=`<g transform="translate(0 3)"><circle r="14" fill="#fffdf5" opacity=".95"/>
          <circle r="13" stroke="${color(q)}" stroke-width="3" stroke-dasharray="5 2" fill="none"/>
          <path d="${SCHOLAR}" fill="${color(q)}" stroke="#253732" stroke-width="1"/></g>`;
        pieces+=place(prev && !prev.players[q].projections?.includes(h)?landing(token):token);
      }
      if(prev && city && !prev.in_city.includes(h)){
        pieces+=place('<circle class="new-city" r="18" fill="none" stroke="#ffe496" stroke-width="2.4" opacity="0"/>');
      }
      const title=[label,terrainNames[t||'river']||t,own[h] && `P${own[h][0]+1} · ${buildingName(own[h][1])}`,
        city && tr('เมือง','City'),annex && tr('ส่วนต่อเติม','Annex'),
        h in held && `P${held[h]+1} · Projection${S.placed_now?.includes(h)?tr(' (สร้างทับได้ตั้งแต่ตาถัดไป)',' (build here from your next turn)'):''}`,
        can[h]?.map(a=>th(a.name)).join(' / ')].filter(Boolean).join(' · ');
      stamps+=`<text class="stamp" x="${x}" y="${y-11}">${esc(label)}</text>`;
      const active=!!can[h], focus=active?button(title):'';
      const halo=active?`<polygon points="${edge}" transform="scale(.934)" fill="none" stroke="#043ed8" stroke-linejoin="round" stroke-width="5.3"/>`:'';
      hits+=place(`${halo}<polygon class="hex${active?' can':''}" data-h="${h}" data-label="${esc(label)}" points="${edge}" ${focus}><title>${esc(title)}</title></polygon>`);
    }));
    S.players.forEach((p,q)=>p.bridges.forEach(b=>{
      const [a,z]=b.split('-');
      const bridge=span(a,z,b===V.white?'#fff':color(q));
      spans+=prev && !prev.players[q].bridges.includes(b)?`<g class="new-bridge">${bridge}</g>`:bridge;
    }));
    let open='';
    if(mine)for(const act of V.legal){
      const m=act.name.match(/^bridge ([A-I]\d+)-([A-I]\d+)$/);
      if(m)open+=span(m[1],m[2],'#6ceaff',act);
    }
    host.innerHTML=`<svg class="atlas" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 668 402" role="group" aria-label="${tr('แผนที่ Age of Innovation','Age of Innovation map')}">
      ${defs}
      <g pointer-events="none">
        <rect width="668" height="402" fill="url(#map-sea)"/><rect width="668" height="402" fill="url(#map-ripples)"/>
        ${shores}${shadows}${islands}<rect width="668" height="402" fill="url(#map-grain)"/>${spans}${pieces}${stamps}
      </g>
      ${hits}${open}
    </svg>`;
    for(const el of host.querySelectorAll('.hex.can'))bind(el,ev=>pick(can[el.dataset.h],ev));
    for(const el of host.querySelectorAll('[data-id]'))bind(el,()=>go('act',{id:el.dataset.id}));
    if(prev){
      animateLandings(host);
      for(const el of host.querySelectorAll('.old-terrain'))el.animate({opacity:[1,0]},250);
      for(const el of host.querySelectorAll('.new-city'))
        el.animate({transform:['scale(.94)','scale(1.36)'],opacity:[1,0]},{duration:350,easing:'ease-out'});
      for(const el of host.querySelectorAll('.new-bridge')){
        el.style.transformBox='fill-box';
        el.style.transformOrigin='center';
        el.animate({transform:['scale(.25)','scale(1)'],opacity:[.45,1]},{duration:265,easing:'ease-out'});
      }
    }
  };
  window.board.trackChanges=trackChanges;
  window.board.landing=landing;
  window.board.animateLandings=animateLandings;

  // Highlight a specific legal target on card focus or hover, without
  // dispatching a click or altering the position. Call focus() to clear.
  window.board.focus = name => {
    const host=document.getElementById('board');
    host.querySelectorAll('.spotlight').forEach(el=>el.classList.remove('spotlight'));
    const act=V?.legal.find(a=>a.name===name);
    if(!act)return;
    const h=hexOf(name);
    const el=host.querySelector(h?`.hex.can[data-h="${h}"]`:`[data-id="${act.id}"]`);
    el?.classList.add('spotlight');
    return el;
  };
})();
