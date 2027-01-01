
const $ = (q) => document.querySelector(q);
const COL = {desert:'--desert',plains:'--plains',swamp:'--swamp',lake:'--lake',forest:'--forest',mountain:'--mountain',wasteland:'--wasteland'};
const css = (t) => t ? getComputedStyle(document.documentElement).getPropertyValue(COL[t]).trim() : '#999';
const MAPS = {
 '3-5':["F~LSPWM~LSPD~","M~~FLFD~FML~S","WLS~MPS~~W~~W","DMW~DW~S~~PMF","PFPD~~~FMLWDP","S~~~LM~DP~SLW","L~PS~FP~~~~~~","~DL~WSDWSLFS~","FMW~DMPLFMWDP"],
 '1-3':["XFMDP~LFMW~XX","~SLSW~SPL~FXX","X~PMF~~D~~DXX","X~WD~F~~MPSXX","XX~~~SPLDWMXX","X~LP~WM~FLDXX","XX~SM~~~~~~XX","X~DFWDFLSF~XX","X~WPMLSPDWMXX"]};
const LET = {D:'desert',P:'plains',S:'swamp',L:'lake',F:'forest',M:'mountain',W:'wasteland'};
const T = {
 RS1:'Workshop 2 VP · Law ทุก 3 ขั้น ได้ scholar',RS2:'Workshop 2 VP · Banking ทุก 3 ขั้น ได้ 4 power',RS3:'Guild 3 VP · Law ทุก 3 ขั้น ได้หนังสือ',RS4:'Guild 3 VP · Medicine ทุก 4 ขั้น ได้พลั่ว',
 RS5:'School 4 VP · Banking ทุกขั้น ได้เหรียญ',RS6:'Palace/University 5 VP · Medicine ทุก 2 ขั้น ได้ tool',RS7:'Palace/University 5 VP · Banking ทุก 2 ขั้น ได้ tool',RS8:'พลั่วละ 2 VP · Engineering ทุกขั้น ได้เหรียญ',
 RS9:'ขึ้นวิชา 1 ขั้น 1 VP · Medicine ทุก 3 ขั้น ได้หนังสือ',RS10:'ตั้งเมือง 5 VP · Engineering ทุก 4 ขั้น ได้พลั่ว',RS11:'ขั้น sailing/terraforming 3 VP · Engineering ทุก 3 ขั้น ได้ scholar',RS12:'Innovation 5 VP · Law ทุก 2 ขั้น ได้ 3 power',
 FS1:'Workshop 2 VP',FS2:'Guild 3 VP',FS3:'School 4 VP',FS4:'Workshop ริมขอบ 3 VP',
 P1:'สะพาน (3)',P2:'1 scholar (3)',P3:'2 tools (4)',P4:'7 เหรียญ (4)',P5:'1 พลั่ว (4)',P6:'2 พลั่ว (6)',
 B1:'1 เล่ม: 5 power',B2:'1 เล่ม: 2 ขั้นในวิชาเดียว',B3:'2 เล่ม: 2 VP ต่อ Guild',B4:'2 เล่ม: Workshop เป็น Guild ฟรี',B5:'2 เล่ม: 6 เหรียญ',B6:'3 เล่ม: 3 พลั่ว',
 B7:'1 เล่ม: 1 scholar',B8:'2 เล่ม: 1 VP ต่อ Workshop',B9:'2 เล่ม: Workshop ฟรีบนช่องว่างสีบ้านช่องไหนก็ได้',
 CT1:'4 VP + 3 tools',CT2:'5 VP + 2 หนังสือ',CT3:'5 VP + 2 พลั่ว',CT4:'6 VP + 6 เหรียญ',CT5:'7 VP + ทุกวิชา 1 ขั้น',CT6:'8 VP + 8 power',CT7:'8 VP + scholar',CT8:'6 VP + Lock Breaker',
 C1:'รายได้ 1 tool + 1 ขั้น',C2:'รายได้ 3 VP + 2 เหรียญ',C3:'รายได้ หนังสือ + 1 power',C4:'ทันที 1 tool, 5 VP, 2 เหรียญ',C5:'ทันที 2 พลั่ว',C6:'2 Annex',C7:'action: 4 power',C8:'ส่ง scholar ได้ 2 VP',C9:'ผ่าน: 2 VP ต่อเมือง',C10:'Workshop ริมขอบ 3 VP',C11:'Tower, รายได้ 2 power + 2 เหรียญ',C12:'ผ่าน: VP เท่าวิชาต่ำสุด',
 C13:'ทันที หนังสือ + Lock Breaker',C14:'ตั้งเมือง: 4 VP + หนังสือ',C15:'ทันที ตั้ง Projection, 6 power, 1 tool',C16:'ทันที 1 tool, ระยะเดินเรือ +1 ตลอดเกม',C17:'action: 1 VP + 1 เหรียญ ต่อ Guild',
 I1:'Deus Ex Machina',I2:'Trading Routes',I3:'Professors',I4:'Architecture',I5:'Census',I6:'Colleges',I7:'Communications',I8:'League of Cities',I9:'Libraries',I10:'Sewerage',I11:'Steam Power',I12:'Steel',I13:'Workshop กลาง',I14:'Guild กลาง',I15:'School กลาง',I16:'University กลาง',I17:'Palace กลาง',I18:'Monument',I19:'Ponte Vecchio',I20:'Metropolis',I21:'Constitution',
 a:'Workshop ริมน้ำ 2 VP, ระยะเดินเรือ +1',b:'scholar, ส่ง scholar ได้ 2 VP',c:'3 power, Guild 3 VP',d:'1 tool, ผ่าน: 4 VP ต่อ Palace/University',e:'หนังสือ, action: พลั่ว',f:'หนังสือ, action: สะพาน',g:'2 tools, action: 1 ขั้น',h:'4 เหรียญ, ผ่าน: 1 ขั้นต่อ School',i:'4 power + 2 เหรียญ',j:'6 เหรียญ',
 k:'3 เหรียญ, ผ่าน: 3 VP ต่อสะพาน',l:'ขึ้นวิชา 1 ขั้น, ผ่าน: 1 VP ต่อ Workshop',m:'4 power, action: ตั้ง Projection',
 L1:'1 tool + Lock Breaker',L2:'1 tool + 3 เหรียญ',L3:'1 scholar',L4:'4 power + สะพาน 1 แห่ง'};
const PAL = ['','5 power · action 2 tools','action 2 พลั่ว','2 power · action School เป็น Guild +3 VP +1 tool','2 power · action Guild ฟรี','4 power · competency 1 แผ่น','2 power + หนังสือ · action 2 ขั้น','4 power · ผ่าน 3 VP ต่อ School','2 เหรียญ 2 power 1 tool · เมืองใช้ค่า 6','1 scholar · บิน (5 VP)','6 เหรียญ · 12 power + 2 หนังสือ','1 tool · แผ่นเมือง 1 แผ่น','8 power · Workshop 2 VP','Guild 3 VP · action 3 เหรียญ + หนังสือ','6 power · sailing 2 ขั้น, เมืองข้ามน้ำ','6 power · 2 พลั่ว 2 สะพาน 2 หนังสือ','2 power + หนังสือ · วาง Guild ที่ไหนก็ได้','2 power · 10 VP',
 '4 power + scholar · ขึ้นวิชาขั้นละ 1 VP','2 power + หนังสือ · ผ่าน 3 VP ต่อแผ่นเมือง','4 power + 4 เหรียญ · ทันที scholar + 4 ขั้น'];
// what is new in the expansion, where a name says too little
const MORE = {
 I19:'สร้าง White Bridge ทันที เพิ่มจากสะพานปกติ 3 แห่ง · สะพานแต่ละแห่งนับเป็น 1 power ตอนตั้งเมือง · เมืองที่ตั้งหลังจากนี้ได้ 2 ขั้นในวิชาเดียว + 2 เหรียญ ต่อสะพานในเมือง',
 I20:'กลุ่มอาคารใหญ่สุดที่ติดกันหรือเชื่อมด้วยสะพาน 6 / 7 / 8 หลังขึ้นไป = 12 / 18 / 24 VP',I21:'VP เท่าค่า power รวมของอาคารทุกหลัง',
 aristocrats:'เริ่มด้วย 4 power · สร้าง Palace หรือ University: 1 tool + พลั่วฟรี 3 อัน (เกม 2 คน 2 อัน) แล้วสร้าง Workshop ต่อได้',
 futurists:'เริ่มด้วย Projection 1 อัน · แผ่นรายได้ใช้ครั้งเดียวในรอบ 2, 4, 6 · รางวัลเมื่อถึง 30 และ 40 VP',
 libellas:'Competency 4 แผ่นแรก: เพิ่มหนังสือ 1 เล่ม + 1 ขั้น + แผ่นของ Libellas 1 แผ่น',
 mechas:'เริ่มด้วย Lock Breaker 1 อัน · book action ทุกครั้ง: 3 VP + 1 ขั้น','river guards':'เริ่มด้วยสะพานฟรี 1 แห่ง · รายได้ 1 tool ต่อสะพานของตัวเอง',urbaneers:'ตั้งเมือง: 3 power + อัป Workshop เป็น Guild ฟรี 1 หลัง',
 lock:'ใช้ตอนเริ่มตา เปิดช่อง action ที่ใช้ไปแล้วในรอบนี้ 1 ช่อง แล้วใช้ช่องนั้นในตานี้เลย ตาละไม่เกิน 1 อัน',
 projection:'จองช่องว่างไว้และขยายต่อจากช่องนั้นได้ มี scholar จากกองของเจ้าของยืนอยู่ ไม่ใช่อาคาร คนอื่นใช้ช่องนี้ไม่ได้ เจ้าของสร้างทับได้ตั้งแต่ตาถัดไปแล้วได้ scholar นั้นเข้ามือ ถ้าเหลือถึงจบเกมเสียอันละ 5 VP'};
const FUTURE = {tools:'2 tools',books:'หนังสือ 2 เล่ม',lock:'Lock Breaker 1 อัน'};
// sides of the Futurists' tiles for 30 and 40 points
const GOAL = [{first:'4 เหรียญ',second:'ตั้ง Projection 1 อัน'},{first:'3 tools',second:'4 ขั้นในวิชาเดียว'}];
const DISC = ['Banking','Law','Engineering','Medicine'];
const KIND = ['Workshop','Guild','School','University','Palace','Tower','Monument'];
const ASK = {draft:'เลือกแผ่นดราฟต์',place:'วางอาคารเริ่มต้น',main:'เลือก action ของตานี้',power:'รับ power จากเพื่อนบ้านไหม','gain book':n=>`เลือกหนังสือที่จะรับ (อีก ${n} เล่ม)`,'pay book':n=>`เลือกหนังสือที่จะจ่าย (อีก ${n} เล่ม)`,levels:n=>`เลือกวิชาที่จะขึ้น 1 ขั้น (อีก ${n} ขั้น)`,'levels in one':n=>`เลือกวิชาที่จะขึ้น ${n} ขั้น`,key:n=>`ใช้กุญแจเมืองขึ้นขั้น 8 ของ ${DISC[n]} ไหม`,city:'เลือกแผ่นเมือง',competency:'เลือก competency',palace:'เลือกแผ่น Palace',spades:n=>'ใช้พลั่ว'+(n?` (เหลือฟรี ${n} อัน)`:''),neutral:n=>`วาง ${KIND[n]} กลาง`,'free guild':'เลือก Workshop ที่จะเป็น Guild',downgrade:'เลือก School ที่จะเปลี่ยนเป็น Guild','place guild':'วาง Guild ฟรี',bridge:n=>n==2?'เลือกที่สร้าง White Bridge':'วางสะพาน',order:'ทำส่วนไหนก่อน','tile order':n=>n==6?'scholar ตัวสุดท้ายไปที่ไหน':'ทำส่วนไหนก่อน','lizard workshop':'วาง Workshop ฟรี (Lizards)',over:'จบเกม',
 'free workshop':'วาง Workshop ฟรีบนช่องว่างสีบ้าน',projection:'เลือกช่องที่จะตั้ง Projection','libella tile':'เลือกแผ่นของ Libellas','future income':n=>`เลือกแผ่นรายได้ของรอบ ${n}`+(n==4?' (แผ่นที่เหลือไปรอบ 6)':''),'profit side':n=>`เลือกรางวัลเมื่อถึง ${n==3?30:40} VP`};
const asked = (ask, n) => typeof ASK[ask]=='function' ? ASK[ask](n) : ASK[ask]||ask;
const ORDER = [{first:'ใช้พลั่วก่อน แล้วสร้างสะพาน',second:'สร้างสะพานก่อน แล้วใช้พลั่ว'},{first:'ใช้พลั่วก่อน แล้ววาง Tower',second:'วาง Tower ก่อน แล้วใช้พลั่ว'},{first:'ใช้พลั่วของแผ่นเมืองก่อน แล้วใช้โบนัสของ Lizards',second:'ใช้โบนัสของ Lizards ก่อน แล้วใช้พลั่วของแผ่นเมือง'}];
// Libellas: a Competency and their own tile at the same time
ORDER[5] = {first:'ทำส่วนของ Competency บนกระดานก่อน แล้วสร้างสะพาน',second:'สร้างสะพานก่อน แล้วทำส่วนของ Competency'};
ORDER[6] = {first:'scholar ตัวสุดท้ายไปอยู่กับ Projection',second:'รับ scholar ตัวสุดท้ายไว้ในมือ'};
// Inventors ใน Desert ที่เลือก C15 ตอนตั้งโต๊ะ
ORDER[7] = {first:'ใช้พลั่วก่อน แล้ววาง Projection',second:'วาง Projection ก่อน แล้วใช้พลั่ว'};
const SKIP = {power:'ไม่รับ',key:'ไม่ใช้กุญแจ',spades:'หยุดใช้พลั่ว',bridge:'ไม่สร้างสะพาน',projection:'ไม่ตั้ง Projection','free guild':'ไม่อัป Workshop',neutral:'ไม่วาง','place guild':'ไม่วาง','lizard workshop':'ไม่วาง','free workshop':'ไม่วาง'};
const CONVERT = {'power scholar':'5 power เป็น scholar','power tool':'3 power เป็น tool','power coin':'1 power เป็นเหรียญ','scholar tool':'scholar เป็น tool','tool coin':'tool เป็นเหรียญ'};
const SPECIAL = {'special e':'แผ่นโบนัส e: 1 พลั่ว','special f':'แผ่นโบนัส f: สะพาน','special g':'แผ่นโบนัส g: 1 ขั้น','special palace 1':'Palace 1: 2 tools','special palace 2':'Palace 2: 2 พลั่ว','special palace 3':'Palace 3: School เป็น Guild','special palace 4':'Palace 4: Guild ฟรี','special palace 6':'Palace 6: 2 ขั้น','special palace 13':'Palace 13: 3 เหรียญ + หนังสือ','special I1':'Deus Ex Machina: 1 พลั่ว','special I3':'Professors: scholar + 3 VP','special C7':'Competency C7: 4 power','special philosophers':'Philosophers: หนังสือ','special psychics':'Psychics: 5 power แล้วเล่นต่อ','moles bridge':'Moles: สะพาน 1 tool','special m':'แผ่นโบนัส m: ตั้ง Projection','special C17':'Competency C17: 1 VP + 1 เหรียญ ต่อ Guild'};
let V = null, human = new Set([0]), busy = false, auto = false;


const cap = (x) => x[0].toUpperCase()+x.slice(1);
// `ask` and `n`: the question, and its amount
function th(name, ask = V.ask, n = V.amount){
  if(hexOf(name)||name.startsWith('bridge '))name=name.replace(/[A-I]\d+/g,displayHex);
  const w = name.split(' ');
  if (SPECIAL[name]) return SPECIAL[name];
  const h = w[1];
  switch(w[0]){
    case 'build': return `สร้าง Workshop ${ask=='free workshop'||ask=='lizard workshop' ? 'ฟรี' : ''}ที่ ${h}`;
    case 'terraform': return `ปรับพื้นที่ ${h} (ยังไม่สร้าง)`;
    case 'partial': return `ปรับพื้นที่ ${h} บางส่วน`;
    case 'workshop': return `วาง Workshop ที่ ${h}`;
    case 'tower': return `วาง Tower ที่ ${h}`;
    case 'guild': return `อัป Workshop ${h} เป็น Guild`;
    case 'school': return `อัป Guild ${h} เป็น School`;
    case 'university': return ask=='place' ? `วาง University ที่ ${h}` : `อัป School ${h} เป็น University`;
    case 'palace': return w[1]=='tile' ? `Palace ${w[2]}: ${PAL[w[2]]}` : `อัป Guild ${h} เป็น Palace`;
    case 'put': return ask=='projection' ? `ตั้ง Projection ที่ ${h}` : ask=='neutral' ? `วาง ${KIND[n]} กลางที่ ${h}` : `วาง Guild ฟรีที่ ${h}`;
    case 'annex': return `วาง Annex ที่ ${h}`;
    case 'downgrade': return `เปลี่ยน School ${h} เป็น Guild`;
    case 'river': return `ตั้งเมืองข้ามแม่น้ำที่ ${w[2]}`;
    case 'bridge': return `${ask=='bridge'&&n==2 ? 'White Bridge' : 'สะพาน'} ${h}`;
    case 'sail': return 'ขึ้น sailing 1 ขั้น';
    case 'terra': return 'ขึ้น terraforming 1 ขั้น';
    case 'innovation': return `Innovation ${h}: ${T[h]}`;
    case 'scholar': return `ส่ง scholar ไป ${w[1]} (+${w[2]} ขั้น)`;
    case 'power': return `Power action ${T[h]}`;
    case 'book': return `Book action ${T[h]}`;
    case 'pass': return h ? `ผ่าน แล้วเอาแผ่น ${h}: ${T[h]}` : 'ผ่าน';
    case 'convert': return h=='book' ? `แปลงหนังสือ ${cap(w[2])} เป็นเหรียญ` : 'แปลง ' + (w[2]=='book' ? `5 power เป็นหนังสือ ${cap(w[3])}` : CONVERT[h+' '+w[2]]);
    case 'tunnel': return 'ใช้อุโมงค์ (1 tool)';
    case 'flight': return 'ใช้การบิน (1 scholar)';
    case 'skip': return SKIP[ask] || 'หยุด / ไม่ใช้';
    case 'yes': return ask=='power' ? `รับ ${n} power (เสีย ${n-1} VP)` : 'ใช้กุญแจ';
    case 'first': case 'second': return ask=='profit side' ? `${n==3?30:40} VP: ${GOAL[n-3][name]}` : ORDER[n][name];
    case 'level': return `${cap(h)} +${ask=='levels in one' ? n : 1} ขั้น`;
    case 'gain': return `รับหนังสือ ${cap(h)}`;
    case 'pay': return `จ่ายหนังสือ ${cap(h)}`;
    case 'libella': return `แผ่น ${h}: ${T[h]}`;
    case 'future': return `รอบ ${n}: ${FUTURE[h]}`;
    case 'city': return `${h}: ${T[h]}`;
    case 'competency': return `${h}: ${T[h]}`;
    case 'faction': return `ฝ่าย ${w.slice(1).join(' ')}`;
    case 'display': { const s = (V.setup.sets||[]).find(s=>s.display==h); return `กระดาน ${h}` + (s ? ` + ${s.faction} + โบนัส ${s.bonus} (${T[s.bonus]})` : ''); }
    case 'bonus': return `โบนัส ${h}: ${T[h]}`;
  }
  return name;
}
const hexOf = (n) => { const m = n.match(/^(?:build|terraform|partial|workshop|tower|guild|school|university|palace|put|annex|downgrade|river city) ([A-I]\d+)$/); return m && m[1]; };
// A used space is on offer again only to a player with a Lock Breaker, who then pays with it.
const covered = (name) => { const h = name.split(' ')[1], S = V.state; return name.startsWith('power ') ? S.used_power.includes(h) : name.startsWith('book ') ? S.used_book.includes(h) : V.who>=0 && S.players[V.who].used.includes(name); };
const again = (name) => covered(name) && V.legal.some(a=>a.name==name);
// an option of the decision at hand, with what there is to know about its tile, faction or piece
function say(a){
  const id = a.name.slice(a.name.indexOf(' ')+1), set = a.name.startsWith('display ') && (V.setup.sets||[]).find(s=>s.display==id);
  const back = /^(build|put) /.test(a.name) && (V.state.players[V.who].projections||[]).includes(id);
  return [th(a.name), set ? MORE[set.faction] && `${set.faction}: ${MORE[set.faction]}` : MORE[id], covered(a.name) && 'ใช้ Lock Breaker เปิดช่องนี้', back && 'ได้ scholar บน Projection เข้ามือ'].filter(Boolean).join(' · ');
}
const pos = (h) => { const r = h.charCodeAt(0)-65, c = +h.slice(1); return [34+c*48+(r%2)*24, 32+r*42]; };

const FIELD = {rounds:'แผ่นคะแนนรอบ',final:'แผ่นคะแนนท้ายเกม',books:'Book actions',innovations:'Innovations',competencies:'Competencies',palaces:'Palaces',displays:'Planning displays',factions:'Factions',bonus:'Bonus tiles'};
// what the server says in English, mostly about a table typed in by hand
function wrong(e){
  const m = e.match(/^(\w+): (?:unknown tile (.*)|needs (\d+) different tiles, got (\d+))$/);
  if (m) return `${FIELD[m[1]]}: ` + (m[3] ? `ต้องใส่ ${m[3]} แผ่นที่ไม่ซ้ำกัน (ใส่มา ${m[4]} แผ่น)` : `ไม่มีแผ่น ${m[2]} หรือเป็นแผ่นของภาคเสริมที่ไม่ได้เลือกใช้`);
  return {'the small side is for 2 or 3 players':'กระดาน Mini เล่นได้ 2 หรือ 3 คน','no network loaded':'ยังไม่ได้โหลด network จึงขอคำแนะนำไม่ได้','this action is not possible now':'ตอนนี้ทำแบบนั้นไม่ได้ ลองโหลดหน้านี้ใหม่','the game is over':'เกมจบแล้ว'}[e] || e;
}
const color = (q) => css(V.state.players[q].display);
const dot = (q) => `<span class="dot" style="background:${color(q)}"></span>`;
const nm = (q) => { const p = V.state.players[q]; return `ที่นั่ง ${q+1}` + (p.faction ? ` · ${p.faction}` : ''); };

const SHAPE = {
 workshop:'M-8,8 V-2 L0,-9 L8,-2 V8 Z', guild:'M-11,9 V-3 L-4,-9 L2,-3 H11 V9 Z', school:'M0,-11 A11,11 0 1 1 -0.1,-11 Z',
 university:'M-11,9 V-4 L0,-12 L11,-4 V9 Z M-5,9 V0 H5 V9', palace:'M-12,9 V-9 H-7 V-5 H-3 V-9 H3 V-5 H7 V-9 H12 V9 Z', tower:'M-5,10 V-10 H5 V10 Z', monument:'M-11,10 L0,-13 L11,10 Z'};
const SCHOLAR = 'M-8,-7 L0,-11 L8,-7 L0,-3.5 Z M-3,-4.5 V-3 A3,3 0 0 0 3,-3 V-4.5 L0,-3 Z M-6.5,9.5 C-6.5,3.5 -3.5,1 0,1 C3.5,1 6.5,3.5 6.5,9.5 Z';
function extras(p){
  const S = V.state, tag = (t, off, title='') => `<span class="tag ${off?'off':''}" title="${title}">${t}</span>`;
  if (!p.projections || S.phase=='draft') return '';
  const none = S.round ? 'รับแล้ว' : 'ยังไม่เลือก', n = p.projections.length;
  return (p.locks ? tag(`Lock Breaker ${p.locks}`, 0, MORE.lock) : '') + (n ? tag(`Projection ${p.projections.map(displayHex).join(', ')} (เหลือถึงจบเกมเสีย ${5*n} VP)`, 0, MORE.projection) : '')
   + (p.faction=='libellas' ? `<div>แผ่นของ Libellas ${['L1','L2','L3','L4'].map(x=>tag(`${x}: ${T[x]}`, !p.libella.includes(x))).join('')}</div>` : '')
   + (p.faction=='futurists' ? `<div>แผ่นของ Futurists ${p.future.map((x,i)=>tag(`รอบ ${2*i+2}: ${FUTURE[x]||none}`, !x && S.round)).join('')}${p.profit.map((x,i)=>tag(`${30+10*i} VP: ${x?GOAL[i][x]:none}`, !x && S.round)).join('')}</div>` : '');
}
function players(){
  const S = V.state;
  $('#players').innerHTML = S.players.map((p,q)=>{
    const i = V.incomes[q], used = new Set(p.used), future = FUTURE[(p.future||[])[(S.round-1)/2]];
    return `<div class="card player ${V.who==q?'turn':''}" style="--c:${color(q)}">
      <div class="row" style="justify-content:space-between"><b>${nm(q)} ${human.has(q)?'(คุณ)':'(AI)'}</b><span class="big">${p.vp} VP</span></div>
      <div class="muted">${p.display||'ยังไม่เลือกกระดาน'}${p.passed?' · ผ่านแล้ว':''}${MORE[p.faction]?` · ${MORE[p.faction]}`:''}</div>
      <div class="row"><span>เหรียญ <b>${p.coins}</b></span><span>tools <b>${p.tools}</b></span><span>scholars <b>${p.scholars}</b></span><span>power <b>${p.bowls.join(' / ')}</b></span></div>
      <div class="row"><span>หนังสือ ${p.books.map((b,d)=>`${DISC[d][0]}${b}`).join(' ')}</span><span>sailing ${p.sail}${p.competencies.includes('C16')?' (+1 จาก C16)':''}</span><span>พลั่วละ ${3-p.terra} tools</span></div>
      <div class="row">${p.levels.map((l,d)=>`<span>${DISC[d]} <b>${l}</b></span>`).join('')}</div>
      <div class="muted">รายได้รอบถัดไป: ${i.coins} เหรียญ, ${i.tools} tools, ${i.scholars} scholars, ${i.power} power, ${i.books} หนังสือ${i.levels?`, ${i.levels} ขั้น`:''}${i.vp?`, ${i.vp} VP`:''}${future?` และแผ่น Futurists ${future}`:''} · กลุ่มใหญ่สุด ${V.areas[q]}</div>
      <div>${p.palace?`<span class="tag ${p.palace_active?'':'off'}" title="${PAL[p.palace]}">Palace ${p.palace}</span>`:''}${p.bonus?`<span class="tag" title="${T[p.bonus]}">โบนัส ${p.bonus}</span>`:''}${p.competencies.map(c=>`<span class="tag" title="${T[c]}">${c}</span>`).join('')}${p.innovations.map(c=>`<span class="tag" title="${MORE[c]||T[c]}">${T[c]}</span>`).join('')}${p.cities.map(c=>`<span class="tag" title="${T[c]}">เมือง ${T[c]}</span>`).join('')}${p.keys?`<span class="tag">กุญแจ ${p.keys}</span>`:''}${p.annexes?`<span class="tag">Annex ${p.annexes}</span>`:''}${extras(p)}</div>
      ${used.size?`<div class="muted">ใช้แล้วรอบนี้: ${[...used].map(u=>SPECIAL[u]+(V.who==q && again(u) ? ' (เปิดใช้อีกได้ด้วย Lock Breaker)' : '')).join(', ')}</div>`:''}
    </div>`; }).join('');
}
const tile = (id, text, cls='', extra='') => `<span class="tile ${cls}"><b>${id}</b> ${text}${extra}</span>`;
const about = (id) => (T[id]||'') + (MORE[id] ? `: ${MORE[id]}` : '');
function tiles(){
  const S = V.state, U = V.setup, t = (id, cls='', extra='') => tile(id, about(id), cls, extra);
  const space = (id, used, name) => t(id, again(name)?'again':used.includes(id)?'used':'', again(name)?' <span class="muted">ใช้แล้ว เปิดได้ด้วย Lock Breaker</span>':'');
  const left = (f) => ` <span class="muted">เหลือในกองกลาง ${9-S.players.reduce((n,p)=>n+f(p),0)}</span>`;
  const place = (d, r) => `${DISC[['banking','law','engineering','medicine'].indexOf(d)]} +${3-r}${r?` และหนังสือ ${r}`:''}`;
  const cost = {column_banking:'Banking 2 + 3',column_law:'Law 2 + 3',column_engineering:'Engineering 2 + 3',column_medicine:'Medicine 2 + 3',split_banking_law:'Banking 2 + Law 2 + 1',split_engineering_medicine:'Engineering 2 + Medicine 2 + 1'};
  $('#tiles').innerHTML = `<h2>คะแนนรอบ</h2><div class="tiles">${U.round_tiles.map((r,i)=>t(r, i+1==S.round?'now':i+1<S.round?'done':'', ` <span class="muted">รอบ ${i+1}</span>`)).join('')}${t(U.final_tile,'',' <span class="muted">รอบ 6</span>')}</div>
  <h2>Power และ book actions</h2><div class="tiles">${['P1','P2','P3','P4','P5','P6'].map(p=>space(p,S.used_power,'power '+p)).join('')}${U.book_actions.map(b=>space(b,S.used_book,'book '+b)).join('')}</div>
  <h2>แผ่นโบนัสที่เปิดอยู่</h2><div class="tiles">${Object.entries(S.open_bonus).map(([b,c])=>t(b,'',` <span class="muted">+${c} เหรียญ</span>`)).join('')}</div>
  <h2>Competencies</h2><div class="tiles">${Object.entries(U.competencies).map(([c,[d,r]])=>t(c,S.competencies_left[c]?'':'used',` <span class="muted">${place(d,r)} · เหลือ ${S.competencies_left[c]}</span>`)).join('')}</div>
  <h2>Innovations</h2><div class="tiles">${Object.entries(U.innovations).map(([c,k])=>t(c,S.innovations_left.includes(c)?'':'used',` <span class="muted">${cost[k]}</span>`)).join('')}</div>
  <h2>Palaces ที่เหลือ</h2><div class="tiles">${S.palaces_left.map(p=>tile(p,PAL[p])).join('')||'<span class="muted">ไม่มี</span>'}</div>
  <h2>แผ่นเมือง</h2><div class="tiles">${Object.entries(S.cities_left).map(([c,k])=>t(c,k?'':'used',` <span class="muted">เหลือ ${k}</span>`)).join('')}</div>
  ${U.expansion?`<h2>ภาคเสริม Future &amp; Past</h2><div class="tiles">${tile('Lock Breaker',MORE.lock,'',left(p=>p.locks))}${tile('Projection',MORE.projection,'',left(p=>p.projections.length))}</div>`:''}`;
}

function displayHex(h){
  const row=MAPS[V.setup.side][h.charCodeAt(0)-65];
  return h[0]+row.slice(0,Number(h.slice(1))+1).replace(/[X~]/g,'').length;
}
