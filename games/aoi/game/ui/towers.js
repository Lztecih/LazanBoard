// Science tracks. The Rust state is authoritative for height and occupation.
// Individual scholar colours are known only when the corresponding log is present.
(() => {
  'use strict';
  const fields=['banking','law','engineering','medicine'];
  const titles=tr(['การธนาคาร (Banking)','กฎหมาย (Law)','วิศวกรรม (Engineering)','การแพทย์ (Medicine)'],
                  ['Banking','Law','Engineering','Medicine']);
  const awards=tr(['3 เหรียญ','6 พลัง','1 เครื่องมือ','3 VP'],['3 coins','6 power','1 tool','3 VP']);
  const neutral=tr('ฝ่ายกลาง','Neutral');
  const charges={3:1,5:2,7:2,12:3};
  const at=(x,y,body)=>`<g transform="translate(${x} ${y})">${body}</g>`;
  const label=(x,y,s,scale=1)=>`<text class="tw-value" transform="translate(${x} ${y}) scale(${scale})">${s}</text>`;
  const art=[
    '<path d="M-14-6L0-13 14-6 13-4H-13ZM-12 7H12V9H-12ZM-14 10H14V12H-14Z M-10-3H-7V6H-10Z M-4-3H-1V6H-4Z M2-3H5V6H2Z M8-3H11V6H8Z"/><circle cy="-8" r="1.7" fill="#b4751d"/>',
    '<path fill="none" stroke-width="1.75" d="M0-13V10M-7 11H7M-12-6L0-8 12-6"/><path d="M-15 2Q-10 11-5 2ZM15 2Q10 11 5 2ZM-4 9H4V11H-4Z"/><path d="M-15 2L-10-6-5 2M15 2L10-6 5 2" fill="none"/><circle r="2" cy="-8"/>',
    Array.from({length:10},(_,i)=>`<rect x="-2.1" y="-14" rx=".6" width="4.2" height="6" transform="rotate(${i*36})"/>`).join('')+'<circle r="10.7"/><circle fill="#91511e" r="7.5"/><circle r="4"/><circle fill="#713d20" r="1.7"/>',
    '<path d="M-5-13H5V-11H3V-4L11 8Q12 12 8 12H-8Q-12 12-11 8L-3-4V-11H-5Z"/><path d="M-4 1Q0-1 4 1L9 9H-9Z" fill="#558b81"/><path d="M-3-9H1M-3-6H0" fill="none"/><circle cx="-2" cy="5" r="1" stroke="none"/>'
  ];
  const metal=['#766046','#eddaa3','#fffbe0','#bf9952','#866338','#ffedb2','#8e6533'];
  const stone=['#3e342c','#c6ad8e','#fff7df','#d8c6a5','#817464','#c5ac8c','#514334'];
  const paints=[
    ['#86531a','#d5992a','#ffe288','#f6bd4e','#a86416'],
    ['#203f62','#376a9c','#92c6df','#4b89ba','#224467'],
    ['#5c3a27','#936442','#d0a074','#ad7951','#79462d'],
    ['#63746c','#b3c7bd','#f6f5df','#d7e1cb','#879c90']
  ];
  const gradient=(id,colors)=>`<linearGradient id="tw-${id}">${colors.map((c,i)=>`<stop offset="${i/(colors.length-1)}" stop-color="${c}"/>`).join('')}</linearGradient>`;
  const defs=`<defs>
    ${gradient('stone',stone)}${gradient('gold',metal)}${paints.map((c,i)=>gradient(i,c)).join('')}
    <linearGradient id="tw-glass" x2=".3" y2="1">
      <stop stop-color="#000" stop-opacity=".38"/><stop offset=".23" stop-color="white" stop-opacity=".08"/>
      <stop offset=".84" stop-color="#150000" stop-opacity=".05"/><stop offset="1" stop-color="#341600" stop-opacity=".36"/>
    </linearGradient>
    <g id="tw-shelf">
      <path d="M-30-1.8H30L27 2.4H-27Z" stroke="#645440" stroke-width=".8" fill="url(#tw-stone)"/>
      <path d="M-30-2H30" stroke="#fff3cd" stroke-width="1.3"/><path d="M-28 .6H28" stroke="#73644b" stroke-width=".7"/>
    </g>
    <g id="tw-post">
      <rect width="5.8" height="23" fill="url(#tw-stone)" stroke="#645344" stroke-width=".5"/>
      <path d="M2.2 3V19M4.2 3V19" stroke="#45372c" opacity=".47" stroke-width=".6"/>
      <path d="M-1 1H7M0 2H6M-1 22H7M0 21H6" stroke="#ffefc6"/>
    </g>
    <g id="tw-scholar" fill="currentColor" stroke="#f5ead5" stroke-width=".95" stroke-linejoin="round">
      <path d="M-8 9L-5 3-8.5 1-3-3V-6L-6-7 0-11 6-7 3-6V-3L8.5 1 5 3 8 9H2L0 6-2 9Z"/>
      <path d="M-7 0L-2-3-2-5 1-4 0-1Z" stroke="none" fill="#fff" opacity=".35"/>
    </g>
  </defs>`;
  function control(name,hint,content,ring){
    const enabled=name && available(name);
    const props=enabled?` role="button" tabindex="0" aria-label="${hint}" data-move="${name}"`:'';
    return `<g class="tw-action${enabled?' can':''}"${props}><title>${hint}</title>${content}${enabled?ring:''}</g>`;
  }
  function head(i) {
    const name='level '+fields[i];
    const cap=`<path d="M-27 55V40L-31 35-21 30-16 12 0 1 16 12 21 30 31 35 27 40V55Z" fill="url(#tw-stone)" stroke="#483c33" stroke-width="1.1"/>
      <path d="M-24 49L-13 29 0 12 13 29 24 49M-30 37H30" fill="none" stroke="#655641" stroke-width="3"/>
      <path d="M-26 37L0 3 26 37M-29 36H29" stroke="#fff7dd" fill="none"/>
      <circle cy="27" r="22" fill="url(#tw-gold)" stroke="#664629"/>
      <circle cy="27" r="18.7" fill="url(#tw-${i})" stroke="#644523" stroke-width="1.4"/>
      <circle cy="27" r="17.5" fill="none" stroke="#fff6c9" stroke-dasharray=".9 2.3" stroke-width="1"/>
      <g transform="translate(0 28)" fill="#fff1bc" stroke="${paints[i][0]}" stroke-width="1.1" stroke-linejoin="round">${art[i]}</g>
      <use href="#tw-shelf" y="53"/>`;
    return control(name,titles[i]+(available(name)?tr(' · เลื่อนขั้นวิชานี้',' · Advance in this discipline'):''),cap,'<circle class="tw-ring" cy="27" r="21"/>');
  }
  function level(d,n,prev,moving) {
    const S=V.state;
    const seats=[];
    S.players.forEach((p,q)=>{if(p.levels[d]===n)seats.push(q)});
    if(S.neutral_levels?.[d]===n)seats.push(-1);
    const power=charges[n];
    const description=[titles[d],tr('ระดับ ','Level ')+n,power && tr(`รับ ${power} พลัง`,`Gain ${power} power`),
      n===8 && tr('ต้องใช้กุญแจ','Requires a key'),n===9 && tr('เพิ่มรายได้ ','Extra income of ')+awards[d],
      n===12 && tr('ขึ้นได้คนเดียว','Only one player can reach this level'),
      ...seats.map(q=>q<0?neutral:'P'+(q+1))].filter(Boolean).join(' · ');
    const prize=power?`<circle cx="19" cy="-1" r="7.4" fill="#702f83" stroke="#f6dba4"/>${label(19,3,power,.85)}`:
      n===8?'<path d="M19-5V6H24M19 2H23" fill="none" stroke="#633916" stroke-width="3.5"/><circle cx="19" cy="-5" r="3" fill="#fff4b7" stroke="#6f4921" stroke-width="1.6"/>':
      n===9?`<path d="M13-8H25V5L19 9 13 5Z" fill="${['#c68619','#682879','#f1deb9','#ae4d26'][d]}" stroke="#fff2ce"/>${label(19,3,[3,6,1,3][d],.85)}`:'';
    const markers=seats.map((q,i)=>{
      const w=seats.length>2?8:10, x=(seats.length>2?i%3-(Math.min(3,seats.length-i+i%3)-1)/2:i-(seats.length-1)/2)*(w+.4);
      const y=seats.length>3?Math.floor(i/3)*9-5:0;
      const paint=q<0?'#58bfd5':css(S.players[q].display);
      const token=at(x,y,`<rect x="${-w/2}" y="${-w/2-1}" width="${w}" height="${w+2}" rx="2" fill="${paint}" stroke="#3c291d" stroke-width="1.6"/>
        <rect x="${-w/2}" y="${-w/2-1}" width="${w}" height="${w+2}" rx="2" fill="url(#tw-glass)" stroke="#fff6dd" stroke-width=".7"/>
        <path d="M${1-w/2} ${-w/2+.4}h${w-2}" stroke="#fff" opacity=".54"/>`);
      const old=q<0?prev?.neutral_levels?.[d]:prev?.players[q].levels[d];
      if(!Number.isInteger(old) || old===n)return token;
      // Travel over the shelves without covering their titles or click targets.
      moving.push(at(0,66+24*(12-n),`<g data-rise="${24*(n-old)}" pointer-events="none">${token}</g>`));
      return '';
    }).join('');
    return at(0,66+24*(12-n),`<g><title>${description}</title>
      <rect x="-26" y="-12" width="52" height="24" fill="url(#tw-${d})"/>
      <rect x="-26" y="-12" width="52" height="24" fill="url(#tw-glass)"/>
      <use href="#tw-post" x="-30" y="-12"/><use href="#tw-post" x="24" y="-12"/>
      <use href="#tw-shelf" y="12"/>${label(-18,4,n,n>9?.86:1)}${prize}${markers}</g>`);
  }
  function slots(d,prev){
    const [three,two]=V.state.scholars_placed[d];
    const sent=[[],[],[]];
    if(V.state.players.length===2)sent[2].push(-1);
    for(const [q,name] of V.log||[]){
      if(name==='scholar '+fields[d]+' 2')sent[2].push(q);
      if(name==='scholar '+fields[d]+' 3')sent[1].push(q);
    }
    return [3,2,2,2,1].map((n,i)=>{
      const filled=i===0?!!three:(i<4 && i<=two);
      const q=filled?(i===0?sent[1][0]:sent[2][i-1]):null;
      const paint=q===-1?'#58bfd5':q==null?'#958e7c':css(V.state.players[q].display);
      const move='scholar '+fields[d]+' '+n;
      const occupant=q===-1?neutral:q==null?tr('ช่องนี้มีคนใช้แล้ว','Occupied'):'P'+(q+1);
      const action=n===1?tr('ส่ง Scholar แล้วคืนเข้ากองสำรอง','Send a Scholar and return it to your supply')
                        :tr('วาง Scholar ประจำช่องนี้','Place a Scholar here permanently');
      const desc=titles[d]+' +'+n+' · '+(filled?occupant:action);
      const frame=n===1?'<path d="M-30-16H30V16H-30Z" fill="url(#tw-stone)" stroke="#4b3d31"/><path d="M-22 3Q-29-4-19-5L-16-2M-20-1L-15-1-15-6" fill="none" stroke="#694825" stroke-width="1.5"/><use href="#tw-shelf" y="-17"/><use href="#tw-shelf" y="16"/>':
        '<rect x="-14.5" y="-14" width="29" height="29" fill="url(#tw-stone)" stroke="#5e4b39"/>';
      const socket=`<circle r="11.5" fill="url(#tw-${d})" stroke="#68503b"/>`;
      let token=filled?`<use href="#tw-scholar" color="${paint}"/>`:label(0,4,'+'+n,.95);
      if(filled && prev && (i===0?!prev.scholars_placed[d][0]:i>prev.scholars_placed[d][1])){
        token=window.board.landing(token);
      }
      return at(n===1?0:(i%2?15:-15),n===1?449:383+30*Math.floor(i/2),
        control(filled?null:move,desc,frame+socket+token,n===1?
          '<rect class="tw-ring" x="-27" y="-13" width="54" height="26" rx="7"/>':'<circle class="tw-ring" r="12"/>'));
    }).join('');
  }
  const previousMove=window.board.trackChanges();
  window.drawTowers=function drawTowers(){
    const root=document.getElementById('towers');
    if(!root)return;
    const prev=previousMove();
    const towers=fields.map((_,i)=>{
      const moving=[];
      const levels=Array.from({length:13},(_,j)=>level(i,12-j,prev,moving)).join('');
      return at(34+68*i,0,head(i)+levels+slots(i,prev)+moving.join(''));
    }).join('');
    root.innerHTML=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 272 474" preserveAspectRatio="none" role="group" aria-label="${tr('หอวิทยาศาสตร์','Science tracks')}">
      ${defs}<path d="M0 118Q48 70 84 110T190 94 272 54V474H0Z" fill="#c9d6d2" opacity=".44"/>
      <path d="M0 234L38 192 81 217 148 167 175 196 271 130V474H0Z" fill="#536c6a" opacity=".38"/>
      <rect y="365" width="272" height="109" fill="#524332"/>${towers}</svg>`;
    for(const el of root.querySelectorAll('.can')){
      const choose=()=>{if(!busy && available(el.dataset.move))window.chooseByName(el.dataset.move)};
      el.onclick=choose;
      el.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();if(!e.repeat)choose();}};
    }
    if(prev){
      window.board.animateLandings(root);
      for(const el of root.querySelectorAll('[data-rise]')){
        el.animate({transform:[`translateY(${el.dataset.rise}px)`,'none']},
          {duration:305,easing:'cubic-bezier(.22,.68,.22,1)'});
      }
    }
  };
})();
