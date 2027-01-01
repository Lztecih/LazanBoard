// Short faces for the market and draft. Full effects live in game.js.
const tileFaces = {
  I1: tr('ทุกวิชา +1 · พลั่ว', 'All tracks +1 · Spade'),
  I2: tr('ผ่าน 2 VP/Guild', 'Pass 2 VP/Guild'),
  I3: '1 Scholar + 3 VP',
  I4: tr('10 VP · ขึ้นวิชาตามชนิดอาคาร', '10 VP · Level/type'),
  I5: tr('VP ตามจำนวนอาคาร', 'VP for buildings'),
  I6: '5 VP/School',
  I7: tr('VP ตามจำนวนกลุ่ม', 'VP for groups'),
  I8: tr('5 VP/เมือง', '5 VP/city'),
  I9: tr('VP จาก 2 วิชาสูงสุด', 'Top 2 tracks in VP'),
  I10: '2 VP/Workshop',
  I11: tr('ขุด +1 · เรือ +1', 'Dig +1 · Sail +1'),
  I12: tr('VP จากสะพาน', 'VP for bridges'),
  I13: tr('Workshop กลาง', 'Neutral Workshop'),
  I14: tr('Guild กลาง', 'Neutral Guild'),
  I15: tr('School กลาง', 'Neutral School'),
  I16: tr('University กลาง', 'Neutral University'),
  I17: tr('Palace กลาง', 'Neutral Palace'),
  I18: tr('อนุสาวรีย์ + 7 VP', 'Monument + 7 VP'),
  I19: tr('สะพานขาว', 'White Bridge'),
  I20: tr('VP จากกลุ่มใหญ่สุด', 'Largest group VP'),
  I21: tr('พลังอาคารเป็น VP', 'Building power in VP'),

  a: tr('ระยะเรือ +1', 'Sailing +1'),
  b: '1 Scholar',
  c: tr('3 พลัง · Guild 3 VP', '3 power · Guild 3 VP'),
  d: tr('1 เครื่องมือ · ผ่านรับ VP', '1 tool · Pass for VP'),
  e: tr('1 เล่ม · 1 พลั่ว', '1 book · 1 spade'),
  f: tr('1 เล่ม · สะพาน', '1 book · Bridge'),
  g: tr('2 เครื่องมือ · วิชา +1', '2 tools · Level +1'),
  h: tr('4 เหรียญ · วิชา +1/School', '4 coins · +1/School'),
  i: tr('4 พลัง + 2 เหรียญ', '4 power + 2 coins'),
  j: tr('6 เหรียญ', '6 coins'),
  k: tr('3 เหรียญ · 3 VP/สะพาน', '3 coins · 3 VP/bridge'),
  l: tr('วิชา +1 · 1 VP/Workshop', 'Level +1 · 1 VP/Workshop'),
  m: tr('4 พลัง · จองช่อง', '4 power · Projection'),

  C1: tr('1 เครื่องมือ · วิชา +1', '1 tool · Level +1'),
  C2: tr('3 VP + 2 เหรียญ', '3 VP + 2 coins'),
  C3: tr('1 เล่ม + 1 พลัง', '1 book + 1 power'),
  C4: tr('1 เครื่องมือ · 5 VP · 2 เหรียญ', '1 tool · 5 VP · 2 coins'),
  C5: tr('2 พลั่ว', '2 spades'),
  C6: tr('ส่วนต่อเติม 2 ชิ้น', '2 Annexes'),
  C7: tr('4 พลัง', '4 power'),
  C8: tr('ส่ง Scholar 2 VP', 'Send Scholar 2 VP'),
  C9: tr('ผ่าน 2 VP/เมือง', 'Pass 2 VP/city'),
  C10: tr('Workshop ริมขอบ 3 VP', 'Edge Workshop 3 VP'),
  C11: tr('วาง Tower', 'Place Tower'),
  C12: tr('VP จากวิชาต่ำสุด', 'Lowest track in VP'),
  C13: tr('1 เล่ม + Lock Breaker', 'Book + Lock Breaker'),
  C14: tr('ตั้งเมือง 4 VP + 1 เล่ม', 'City 4 VP + 1 book'),
  C15: tr('จองช่อง · 6 พลัง', 'Projection · 6 power'),
  C16: tr('1 เครื่องมือ · เรือ +1', '1 tool · Sail +1'),
  C17: tr('1 VP + 1 เหรียญ/Guild', '1 VP + 1 coin/Guild'),

  PL1: tr('2 เครื่องมือ', '2 tools'),
  PL2: tr('2 พลั่ว', '2 spades'),
  PL3: 'School → Guild',
  PL4: tr('อัป Guild ฟรี', 'Free Guild upgrade'),
  PL5: tr('เลือก Competency', 'Take a Competency'),
  PL6: tr('ขึ้นวิชา 2 ขั้น', '2 science levels'),
  PL7: tr('ผ่าน 3 VP/School', 'Pass 3 VP/School'),
  PL8: tr('ตั้งเมืองใช้ 6 พลัง', '6-power cities'),
  PL9: tr('บิน 5 VP', 'Flight 5 VP'),
  PL10: tr('12 พลัง + 2 เล่ม', '12 power + 2 books'),
  PL11: tr('หยิบแผ่นเมือง', 'Take a city tile'),
  PL12: '2 VP/Workshop',
  PL13: tr('3 เหรียญ + 1 เล่ม', '3 coins + 1 book'),
  PL14: tr('เรือ +2 · เมืองข้ามน้ำ', 'Sail +2 · River cities'),
  PL15: tr('2 พลั่ว · 2 สะพาน · 2 เล่ม', '2 spades · 2 bridges · 2 books'),
  PL16: tr('วาง Guild ที่ไหนก็ได้', 'Guild anywhere'),
  PL17: '10 VP',
  PL18: tr('1 VP/ขั้นวิชา', '1 VP/science level'),
  PL19: tr('ผ่าน 3 VP/แผ่นเมือง', 'Pass 3 VP/city tile'),
  PL20: tr('1 Scholar · วิชา +4', '1 Scholar · 4 levels')
};

function briefTile(id) {
  const key = String(id).replace(/^(?:palace(?: tile)?\s*|PL)?(\d+)$/i, 'PL$1');
  return Object.hasOwn(tileFaces, key) ? tileFaces[key] : '';
}

// Follow State::class_cost and has_palace. A drafted tile is not a building.
function innovationPrice(id, q = V?.who) {
  const slot = V?.setup?.innovations?.[id];
  const p = V?.state?.players?.[q];
  if (!p || typeof slot !== 'string') return '';
  const n = p.innovations.length;
  if (n >= 3) return tr('ครบ 3 แผ่นแล้ว', '3-tile limit reached');
  const names = {
    banking: tr('การธนาคาร', 'Banking'), law: tr('กฎหมาย', 'Law'),
    engineering: tr('วิศวกรรม', 'Engineering'), medicine: tr('การแพทย์', 'Medicine')
  };
  const fixed = slot.split('_').slice(1);
  if (!fixed.length || fixed.some(d => !Object.hasOwn(names, d))) return '';
  const extra = n === 2 ? 2 : n === 1 && p.display !== 'wasteland' ? 1 : 0;
  const any = 5 - 2 * fixed.length + extra;
  const price = fixed.map(d => tr(`${names[d]} 2 เล่ม`, `2 ${names[d]}`));
  price.push(tr(`สีใดก็ได้ ${any} เล่ม`, `${any} ${any === 1 ? 'book' : 'books'} of any color`));
  if (!Object.values(p.buildings).some(b => b === 'palace' || b === 'palace neutral')) {
    price.push(tr('5 เหรียญ', '5 coins'));
  }
  return price.join(' + ');
}
