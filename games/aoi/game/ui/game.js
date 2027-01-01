
const $ = (q) => document.querySelector(q);
const COL = {desert:'--desert',plains:'--plains',swamp:'--swamp',lake:'--lake',forest:'--forest',mountain:'--mountain',wasteland:'--wasteland'};
const css = (t) => t ? getComputedStyle(document.documentElement).getPropertyValue(COL[t]).trim() : '#999';
const MAPS = {
 '3-5':["F~LSPWM~LSPD~","M~~FLFD~FML~S","WLS~MPS~~W~~W","DMW~DW~S~~PMF","PFPD~~~FMLWDP","S~~~LM~DP~SLW","L~PS~FP~~~~~~","~DL~WSDWSLFS~","FMW~DMPLFMWDP"],
 '1-3':["XFMDP~LFMW~XX","~SLSW~SPL~FXX","X~PMF~~D~~DXX","X~WD~F~~MPSXX","XX~~~SPLDWMXX","X~LP~WM~FLDXX","XX~SM~~~~~~XX","X~DFWDFLSF~XX","X~WPMLSPDWMXX"]};
const LET = {D:'desert',P:'plains',S:'swamp',L:'lake',F:'forest',M:'mountain',W:'wasteland'};
// Keep both translations next to the tile ID. The table also reads costs from
// the leading book count or trailing power cost, and scores from the VP label.
const T = {
  RS1: tr('Workshop 2 VP · ทุก 3 ขั้นใน Law ได้ Scholar 1 คน', '2 VP per Workshop · 1 Scholar per 3 Law levels'),
  RS2: tr('Workshop 2 VP · ทุก 3 ขั้นใน Banking ได้ 4 พลัง', '2 VP per Workshop · 4 power per 3 Banking levels'),
  RS3: tr('Guild 3 VP · ทุก 3 ขั้นใน Law ได้หนังสือ 1 เล่ม', '3 VP per Guild · 1 book per 3 Law levels'),
  RS4: tr('Guild 3 VP · ทุก 4 ขั้นใน Medicine ได้พลั่ว 1 อัน', '3 VP per Guild · 1 spade per 4 Medicine levels'),
  RS5: tr('School 4 VP · ได้ 1 เหรียญต่อขั้นใน Banking', '4 VP per School · 1 coin per Banking level'),
  RS6: tr('Palace หรือ University 5 VP · ทุก 2 ขั้นใน Medicine ได้ 1 เครื่องมือ', '5 VP per Palace or University · 1 tool per 2 Medicine levels'),
  RS7: tr('Palace หรือ University 5 VP · ทุก 2 ขั้นใน Banking ได้ 1 เครื่องมือ', '5 VP per Palace or University · 1 tool per 2 Banking levels'),
  RS8: tr('พลั่วละ 2 VP · ได้ 1 เหรียญต่อขั้นใน Engineering', '2 VP per spade · 1 coin per Engineering level'),
  RS9: tr('ขึ้นวิชาขั้นละ 1 VP · ทุก 3 ขั้นใน Medicine ได้หนังสือ 1 เล่ม', '1 VP per science level · 1 book per 3 Medicine levels'),
  RS10: tr('ตั้งเมือง 5 VP · ทุก 4 ขั้นใน Engineering ได้พลั่ว 1 อัน', '5 VP per city · 1 spade per 4 Engineering levels'),
  RS11: tr('เดินเรือหรือปรับภูมิประเทศขั้นละ 3 VP · ทุก 3 ขั้นใน Engineering ได้ Scholar 1 คน', '3 VP per Sailing or Terraforming level · 1 Scholar per 3 Engineering levels'),
  RS12: tr('Innovation 5 VP · ทุก 2 ขั้นใน Law ได้ 3 พลัง', '5 VP per Innovation · 3 power per 2 Law levels'),
  FS1: tr('Workshop 2 VP', '2 VP per Workshop'),
  FS2: tr('Guild 3 VP', '3 VP per Guild'),
  FS3: tr('School 4 VP', '4 VP per School'),
  FS4: tr('Workshop ริมขอบ 3 VP', '3 VP per Workshop on the edge'),
  P1: tr('สะพาน (3)', 'Bridge (3)'),
  P2: tr('Scholar 1 คน (3)', '1 Scholar (3)'),
  P3: tr('2 เครื่องมือ (4)', '2 tools (4)'),
  P4: tr('7 เหรียญ (4)', '7 coins (4)'),
  P5: tr('1 พลั่ว (4)', '1 spade (4)'),
  P6: tr('2 พลั่ว (6)', '2 spades (6)'),
  B1: tr('1 เล่ม → 5 พลัง', '1 book → 5 power'),
  B2: tr('1 เล่ม → ขึ้นวิชาเดียว 2 ขั้น', '1 book → 2 levels in one discipline'),
  B3: tr('2 เล่ม → 2 VP ต่อ Guild', '2 books → 2 VP per Guild'),
  B4: tr('2 เล่ม → อัป Workshop เป็น Guild ฟรี', '2 books → Upgrade a Workshop to a Guild for free'),
  B5: tr('2 เล่ม → 6 เหรียญ', '2 books → 6 coins'),
  B6: tr('3 เล่ม → 3 พลั่ว', '3 books → 3 spades'),
  B7: tr('1 เล่ม → Scholar 1 คน', '1 book → 1 Scholar'),
  B8: tr('2 เล่ม → 1 VP ต่อ Workshop', '2 books → 1 VP per Workshop'),
  B9: tr('2 เล่ม → สร้าง Workshop ฟรีบนช่องว่างสีของคุณที่ใดก็ได้', '2 books → Build a free Workshop on any empty home terrain'),
  CT1: tr('4 VP + 3 เครื่องมือ', '4 VP + 3 tools'),
  CT2: tr('5 VP + หนังสือ 2 เล่ม', '5 VP + 2 books'),
  CT3: tr('5 VP + 2 พลั่ว', '5 VP + 2 spades'),
  CT4: tr('6 VP + 6 เหรียญ', '6 VP + 6 coins'),
  CT5: tr('7 VP + ขึ้นทุกวิชา 1 ขั้น', '7 VP + 1 level in each discipline'),
  CT6: tr('8 VP + 8 พลัง', '8 VP + 8 power'),
  CT7: tr('8 VP + Scholar 1 คน', '8 VP + 1 Scholar'),
  CT8: '6 VP + 1 Lock Breaker',
  C1: tr('รายได้ 1 เครื่องมือ + ขึ้นวิชา 1 ขั้น', 'Income · 1 tool and 1 science level'),
  C2: tr('รายได้ 3 VP + 2 เหรียญ', 'Income · 3 VP and 2 coins'),
  C3: tr('รายได้ หนังสือ 1 เล่ม + 1 พลัง', 'Income · 1 book and 1 power'),
  C4: tr('รับทันที 1 เครื่องมือ 5 VP และ 2 เหรียญ', 'Gain 1 tool, 5 VP and 2 coins now'),
  C5: tr('รับ 2 พลั่วทันที', 'Gain 2 spades now'),
  C6: tr('ส่วนต่อเติม 2 ชิ้น', '2 Annexes'),
  C7: tr('แอ็กชันรับ 4 พลัง', 'Action · Gain 4 power'),
  C8: tr('ส่ง Scholar ได้ 2 VP', 'Gain 2 VP when you send a Scholar'),
  C9: tr('เมื่อผ่าน ได้ 2 VP ต่อเมือง', 'Pass · 2 VP per city'),
  C10: tr('Workshop ริมขอบ 3 VP', '3 VP per Workshop on the edge'),
  C11: tr('วาง Tower · รายได้ 2 พลัง + 2 เหรียญ', 'Place a Tower · Income of 2 power and 2 coins'),
  C12: tr('เมื่อผ่าน ได้ VP เท่าระดับวิชาที่ต่ำสุด', 'Pass · Score your lowest science level in VP'),
  C13: tr('รับหนังสือ 1 เล่มและ Lock Breaker 1 อันทันที', 'Gain 1 book and 1 Lock Breaker now'),
  C14: tr('ตั้งเมืองได้ 4 VP และหนังสือ 1 เล่ม', 'Gain 4 VP and 1 book when you found a city'),
  C15: tr('วาง Projection ทันที รับ 6 พลังและ 1 เครื่องมือ', 'Place a Projection now and gain 6 power and 1 tool'),
  C16: tr('รับ 1 เครื่องมือทันที เดินเรือไกลขึ้น 1 ช่องตลอดเกม', 'Gain 1 tool now and +1 Sailing range for the rest of the game'),
  C17: tr('แอ็กชันรับ 1 VP และ 1 เหรียญต่อ Guild', 'Action · Gain 1 VP and 1 coin per Guild'),
  I1:'Deus Ex Machina', I2:'Trading Routes', I3:'Professors', I4:'Architecture', I5:'Census', I6:'Colleges',
  I7:'Communications', I8:'League of Cities', I9:'Libraries', I10:'Sewerage', I11:'Steam Power', I12:'Steel',
  I13: tr('Workshop กลาง', 'Neutral Workshop'), I14: tr('Guild กลาง', 'Neutral Guild'),
  I15: tr('School กลาง', 'Neutral School'), I16: tr('University กลาง', 'Neutral University'),
  I17: tr('Palace กลาง', 'Neutral Palace'), I18:'Monument', I19:'Ponte Vecchio', I20:'Metropolis', I21:'Constitution',
  a: tr('ช่วงแอ็กชัน เดินเรือไกลขึ้น 1 ช่อง และได้ 2 VP ทุกครั้งที่สร้าง Workshop ริมแม่น้ำ', 'During the action phase, sail 1 space farther and score 2 VP each time you build a riverside Workshop.'),
  b: tr('รายได้ · Scholar 1 คน · ได้ 2 VP ทุกครั้งที่ส่ง Scholar ขึ้นวิชา', 'Income · 1 Scholar. Score 2 VP each time you send a Scholar to a science track.'),
  c: tr('รายได้ · 3 พลัง · ได้ 3 VP ทุกครั้งที่สร้าง Guild ในช่วงแอ็กชัน', 'Income · 3 power. Score 3 VP each time you build a Guild during the action phase.'),
  d: tr('รายได้ · 1 เครื่องมือ · เมื่อผ่าน ได้ 4 VP ต่อ Palace หรือ University', 'Income · 1 tool. When you pass, score 4 VP per Palace or University.'),
  e: tr('รายได้ · หนังสือ 1 เล่ม · แอ็กชันพิเศษใช้พลั่ว 1 อัน', 'Income · 1 book. Special action · Use 1 spade.'),
  f: tr('รายได้ · หนังสือ 1 เล่ม · แอ็กชันพิเศษสร้างสะพาน', 'Income · 1 book. Special action · Build a bridge.'),
  g: tr('รายได้ · 2 เครื่องมือ · แอ็กชันพิเศษขึ้นวิชา 1 ขั้น', 'Income · 2 tools. Special action · Advance 1 science level.'),
  h: tr('รายได้ · 4 เหรียญ · เมื่อผ่าน ขึ้นวิชา 1 ขั้นต่อ School', 'Income · 4 coins. When you pass, advance 1 science level per School.'),
  i: tr('รายได้ · 4 พลังและ 2 เหรียญ', 'Income · 4 power and 2 coins'),
  j: tr('รายได้ · 6 เหรียญ', 'Income · 6 coins'),
  k: tr('รายได้ · 3 เหรียญ · เมื่อผ่าน ได้ 3 VP ต่อสะพานของคุณ', 'Income · 3 coins. When you pass, score 3 VP per bridge you own.'),
  l: tr('รายได้ · ขึ้นวิชา 1 ขั้น · เมื่อผ่าน ได้ 1 VP ต่อ Workshop', 'Income · 1 science level. When you pass, score 1 VP per Workshop.'),
  m: tr('รายได้ · 4 พลัง · แอ็กชันพิเศษวาง Projection', 'Income · 4 power. Special action · Place a Projection.'),
  L1: tr('1 เครื่องมือ + Lock Breaker 1 อัน', '1 tool and 1 Lock Breaker'),
  L2: tr('1 เครื่องมือ + 3 เหรียญ', '1 tool and 3 coins'),
  L3: tr('Scholar 1 คน', '1 Scholar'),
  L4: tr('4 พลัง + สะพาน 1 แห่ง', '4 power and 1 bridge')
};
const PAL = [
  '',
  tr('รายได้ 5 พลัง · แอ็กชันพิเศษรับ 2 เครื่องมือ', 'Income of 5 power. Special action · Gain 2 tools.'),
  tr('แอ็กชันพิเศษใช้พลั่ว 2 อัน', 'Special action · Use 2 spades.'),
  tr('รายได้ 2 พลัง · แอ็กชันพิเศษเปลี่ยน School เป็น Guild เพื่อรับ 3 VP และ 1 เครื่องมือ', 'Income of 2 power. Special action · Downgrade a School to a Guild for 3 VP and 1 tool.'),
  tr('รายได้ 2 พลัง · แอ็กชันพิเศษอัป Workshop เป็น Guild ฟรี', 'Income of 2 power. Special action · Upgrade a Workshop to a Guild for free.'),
  tr('รายได้ 4 พลัง · เมื่อเปิดใช้ เลือก Competency 1 แผ่น', 'Income of 4 power. Take 1 Competency when you activate this tile.'),
  tr('รายได้ 2 พลังและหนังสือ 1 เล่ม · แอ็กชันพิเศษขึ้นวิชาเดียว 2 ขั้น', 'Income of 2 power and 1 book. Special action · Advance 2 levels in one discipline.'),
  tr('รายได้ 4 พลัง · เมื่อผ่าน ได้ 3 VP ต่อ School', 'Income of 4 power. When you pass, score 3 VP per School.'),
  tr('รายได้ 2 เหรียญ 2 พลัง และ 1 เครื่องมือ · ตั้งเมืองใช้พลังรวม 6 แทน 7', 'Income of 2 coins, 2 power and 1 tool. Your cities require 6 power instead of 7.'),
  tr('รายได้ Scholar 1 คน · ใช้ Scholar 1 คนบินข้าม 1–2 ช่อง รับ 5 VP', 'Income of 1 Scholar. Spend 1 Scholar to fly over 1 or 2 hexes and score 5 VP.'),
  tr('รายได้ 6 เหรียญ · เมื่อเปิดใช้ รับ 12 พลังและหนังสือ 2 เล่ม', 'Income of 6 coins. Gain 12 power and 2 books when you activate this tile.'),
  tr('รายได้ 1 เครื่องมือ · เมื่อเปิดใช้ เลือกแผ่นเมือง 1 แผ่น', 'Income of 1 tool. Take 1 city tile when you activate this tile.'),
  tr('รายได้ 8 พลัง · สร้าง Workshop ในช่วงแอ็กชันได้หลังละ 2 VP', 'Income of 8 power. Score 2 VP for each Workshop you build during the action phase.'),
  tr('สร้าง Guild ในช่วงแอ็กชันได้หลังละ 3 VP · แอ็กชันพิเศษรับ 3 เหรียญและหนังสือ 1 เล่ม', 'Score 3 VP for each Guild you build during the action phase. Special action · Gain 3 coins and 1 book.'),
  tr('รายได้ 6 พลัง · เมื่อเปิดใช้ เพิ่มระดับเดินเรือ 2 ขั้น จากนั้นตั้งเมืองข้ามแม่น้ำได้', 'Income of 6 power. Advance Sailing 2 steps when you activate this tile. You can now found cities across rivers.'),
  tr('รายได้ 6 พลัง · เมื่อเปิดใช้ รับพลั่ว 2 อัน สะพาน 2 แห่ง และหนังสือ 2 เล่ม', 'Income of 6 power. Gain 2 spades, 2 bridges and 2 books when you activate this tile.'),
  tr('รายได้ 2 พลังและหนังสือ 1 เล่ม · เมื่อเปิดใช้ วาง Guild ฟรีบนช่องว่างสีของคุณที่ใดก็ได้', 'Income of 2 power and 1 book. When you activate this tile, place a free Guild on any empty home terrain.'),
  tr('รายได้ 2 พลัง · เมื่อเปิดใช้ รับ 10 VP', 'Income of 2 power. Score 10 VP when you activate this tile.'),
  tr('รายได้ 4 พลังและ Scholar 1 คน · ได้ 1 VP ทุกครั้งที่ขึ้นวิชา 1 ขั้น', 'Income of 4 power and 1 Scholar. Score 1 VP for each science level you advance.'),
  tr('รายได้ 2 พลังและหนังสือ 1 เล่ม · เมื่อผ่าน ได้ 3 VP ต่อแผ่นเมือง', 'Income of 2 power and 1 book. When you pass, score 3 VP per city tile.'),
  tr('รายได้ 4 พลังและ 4 เหรียญ · เมื่อเปิดใช้ รับ Scholar 1 คนและขึ้นวิชารวม 4 ขั้น', 'Income of 4 power and 4 coins. Gain 1 Scholar and 4 science levels when you activate this tile.')
];
const neutralPlacement=tr(' วางอาคารได้ทันทีบนช่องว่างที่ไปถึง หากต้องปรับพื้นที่ให้จ่ายเครื่องมือ หรือจะข้ามการวางก็ได้', ' You may place it now on a reachable empty hex. Pay tools for any terraforming.');
const MORE = {
  I1: tr('รับหนังสือ 1 เล่มและขึ้นทุกวิชา 1 ขั้นทันที แต่ละรอบใช้แอ็กชันพิเศษเพื่อรับพลั่ว 1 อันได้', 'Gain 1 book and advance 1 level in every discipline now. Each round you can use a special action for 1 spade.'),
  I2: tr('ทุกครั้งที่ผ่าน ได้ 2 VP ต่อ Guild ที่คุณมี รวม Guild กลางด้วย', 'Each time you pass, score 2 VP per Guild you own, including neutral Guilds.'),
  I3: tr('แต่ละรอบใช้แอ็กชันพิเศษเพื่อรับ Scholar 1 คนและ 3 VP ได้', 'Each round you can use a special action to gain 1 Scholar and 3 VP.'),
  I4: tr('รับ 10 VP ทันที แล้วขึ้นวิชา 1 ขั้นต่อประเภทอาคารที่คุณมี เลือกวิชาได้ทีละขั้น', 'Score 10 VP now and advance 1 science level for each different building type you own. Choose a discipline for each step.'),
  I5: tr('นับอาคารของคุณตอนหยิบแผ่นนี้ ถ้ามี 7–8 หลังได้ 8 VP, 9–10 หลังได้ 12 VP, 11 หลังขึ้นไปได้ 18 VP', 'Count your buildings now. Score 8 VP for 7–8 buildings, 12 VP for 9–10, or 18 VP for 11 or more.'),
  I6: tr('รับทันที 5 VP ต่อ School ที่คุณมี รวม School กลางด้วย', 'Score 5 VP now per School you own, including neutral Schools.'),
  I7: tr('นับกลุ่มอาคารของคุณตอนนี้ อาคารที่ติดกันหรือเชื่อมด้วยสะพานของคุณอยู่กลุ่มเดียวกัน ถ้ามี 4 กลุ่มได้ 8 VP, 5 กลุ่มได้ 12 VP, 6 กลุ่มขึ้นไปได้ 18 VP', 'Count your separate groups now. Adjacent buildings and those linked by your bridges form one group. Score 8 VP for 4 groups, 12 VP for 5, or 18 VP for 6 or more.'),
  I8: tr('รับทันที 5 VP ต่อแผ่นเมืองที่คุณมี', 'Score 5 VP now for each city tile you own.'),
  I9: tr('รวมระดับวิชา 2 วิชาที่สูงที่สุดของคุณ แล้วรับ VP เท่าผลรวมนั้นทันที', 'Add your two highest science levels. Score that many VP now.'),
  I10: tr('รับทันที 2 VP ต่อ Workshop ที่คุณมี รวม Workshop กลางด้วย', 'Score 2 VP now per Workshop you own, including neutral Workshops.'),
  I11: tr('รับ Scholar 1 คนทันที เพิ่มระดับการปรับภูมิประเทศและการเดินเรืออย่างละ 1 ขั้นถ้ายังไม่เต็ม รับรางวัลของขั้นที่ขึ้นถึงด้วย', 'Gain 1 Scholar now. Advance Terraforming and Sailing 1 step each if possible and collect the track rewards.'),
  I12: tr('นับเฉพาะสะพานของคุณที่มีอาคารของคุณอย่างน้อยหนึ่งฝั่ง รับทันที 8 VP ถ้ามี 1 แห่ง, 12 VP ถ้ามี 2 แห่ง, 18 VP ถ้ามี 3 แห่งขึ้นไป', 'Count your bridges with one of your buildings on at least one end. Score 8 VP now for 1 bridge, 12 VP for 2, or 18 VP for 3 or more.'),
  I13: tr('รับ 3 เครื่องมือในแต่ละช่วงรายได้', 'Gain 3 tools each income phase.')+neutralPlacement,
  I14: tr('รับ 5 เหรียญในแต่ละช่วงรายได้', 'Gain 5 coins each income phase.')+neutralPlacement,
  I15: tr('เลือก Competency 1 แผ่นแม้จะข้ามการวาง School', 'Take 1 Competency even if you skip placing the School.')+neutralPlacement,
  I16: tr('รับ 2 VP ในแต่ละช่วงรายได้ เมืองที่มี University ใช้อาคารอย่างน้อย 3 หลัง', 'Gain 2 VP each income phase. A city with a University needs only 3 buildings.')+neutralPlacement,
  I17: tr('เพิ่มเม็ดพลังใหม่ 2 เม็ดลงถ้วย III ทันที รับ 4 พลังในแต่ละช่วงรายได้ Palace กลางช่วยยกเว้นค่า Innovation 5 เหรียญ แต่ไม่เปิดใช้แผ่น Palace', 'Add 2 new power tokens to bowl III now. Gain 4 power each income phase. A neutral Palace waives the 5-coin Innovation fee but does not activate your Palace tile.')+neutralPlacement,
  I18: tr('รับ 7 VP ทันที Monument มีพลัง 4 เมืองที่มี Monument ใช้อาคารแค่ 2 หลังถ้าพลังรวมถึงเกณฑ์', 'Score 7 VP now. The Monument has 4 power. A city with it needs only 2 buildings if they meet the power requirement.')+neutralPlacement,
  I19: tr('สร้างสะพานขาวเพิ่มจากสะพานปกติ 3 แห่ง สะพานของคุณแต่ละแห่งนับเป็น 1 พลังตอนตั้งเมือง เมื่อคุณตั้งเมือง ได้ 2 เหรียญและขึ้นวิชา 2 ขั้นต่อสะพานของคุณในเมือง เลือกวิชาได้ทีละขั้น', 'Build a White Bridge in addition to your three regular bridges. Each of your bridges counts as 1 power when founding a city. Gain 2 coins and 2 science levels per bridge you own in the new city. Choose a discipline for each step.'),
  I20: tr('นับกลุ่มอาคารที่ติดกันหรือเชื่อมด้วยสะพานของคุณกลุ่มใหญ่สุดตอนนี้ 6 หลังได้ 12 VP, 7 หลังได้ 18 VP, 8 หลังขึ้นไปได้ 24 VP', 'Count your largest group of adjacent buildings or buildings linked by your bridges now. Score 12 VP for 6 buildings, 18 VP for 7, or 24 VP for 8 or more.'),
  I21: tr('รับ VP ทันทีเท่าพลังรวมของอาคารทุกหลังของคุณ', 'Score the total power of your buildings in VP now.'),
  aristocrats: tr('เริ่มด้วย 4 พลัง สร้าง Palace หรือ University แล้วได้ 1 เครื่องมือและพลั่วฟรี 3 อัน (เกม 2 คนได้ 2 อัน) สร้าง Workshop ต่อได้', 'Start with 4 power. Build a Palace or University to gain 1 tool and 3 free spades (2 in a two-player game). You may then build a Workshop.'),
  futurists: tr('เริ่มด้วย Projection 1 อัน ใช้แผ่นรายได้ครั้งละแผ่นในรอบ 2, 4 และ 6 รับรางวัลเมื่อถึง 30 และ 40 VP', 'Start with 1 Projection. Use a different income tile in rounds 2, 4 and 6. Choose rewards at 30 and 40 VP.'),
  libellas: tr('เมื่อหยิบ Competency แต่ละแผ่นใน 4 แผ่นแรก ได้หนังสือ 1 เล่ม ขึ้นวิชา 1 ขั้น และหยิบแผ่น Libellas 1 แผ่น', 'Each of your first 4 Competencies gives you 1 extra book, 1 science level and 1 Libellas tile.'),
  mechas: tr('เริ่มด้วย Lock Breaker 1 อัน ใช้แอ็กชันหนังสือแต่ละครั้งได้ 3 VP และขึ้นวิชา 1 ขั้น', 'Start with 1 Lock Breaker. Gain 3 VP and 1 science level for each book action.'),
  'river guards': tr('เริ่มด้วยสะพานฟรี 1 แห่ง ได้รายได้ 1 เครื่องมือต่อสะพานของคุณ', 'Start with a free bridge. Collect 1 tool per bridge you own during income.'),
  urbaneers: tr('ตั้งเมืองได้ 3 พลังและอัป Workshop เป็น Guild ฟรี 1 หลัง', 'Found a city to gain 3 power and upgrade one Workshop to a Guild for free.'),
  lock: tr('ใช้ตอนเริ่มตาเพื่อเปิดช่องแอ็กชันที่ใช้ไปแล้วในรอบนี้ แล้วใช้ช่องนั้นได้ทันที ใช้ได้ตาละ 1 อัน', 'At the start of your turn, reopen an action space used this round and use it immediately. Spend at most 1 Lock Breaker per turn.'),
  projection: tr('วาง Scholar จากกองของคุณเพื่อจองช่องว่างและขยายพื้นที่จากช่องนั้นได้ ช่องที่จองไม่นับเป็นอาคาร คนอื่นใช้ไม่ได้ ตั้งแต่ตาถัดไปคุณสร้างทับแล้วรับ Scholar เข้ามือได้ จบเกมเสีย 5 VP ต่อช่องที่ยังจองอยู่', 'Reserve an empty hex with a Scholar from your supply. You can expand from it. Others cannot use it, and it does not count as a building. From your next turn, build there to take the Scholar into your hand. Lose 5 VP for each unused Projection at game end.')
};
const FUTURE = {tools:tr('2 เครื่องมือ','2 tools'), books:tr('หนังสือ 2 เล่ม','2 books'), lock:tr('Lock Breaker 1 อัน','1 Lock Breaker')};
const GOAL = [
  {first:tr('4 เหรียญ','4 coins'), second:tr('วาง Projection 1 อัน','Place 1 Projection')},
  {first:tr('3 เครื่องมือ','3 tools'), second:tr('ขึ้นวิชาเดียว 4 ขั้น','Advance 4 levels in one discipline')}
];
const DISC = ['Banking','Law','Engineering','Medicine'];
const KIND = ['Workshop','Guild','School','University','Palace','Tower','Monument'];
const ASK = {
  draft: tr('เลือกแผ่นดราฟต์', 'Choose a draft tile'),
  place: tr('วางอาคารเริ่มต้น', 'Place a starting building'),
  main: tr('เลือกแอ็กชันของตานี้', 'Choose an action'),
  power: tr('รับพลังจากเพื่อนบ้านไหม', 'Accept power from a neighbor?'),
  'gain book': n=>tr(`เลือกหนังสือที่จะรับ (อีก ${n} เล่ม)`, `Choose a book to receive (${n} left)`),
  'pay book': n=>tr(`เลือกหนังสือที่จะจ่าย (อีก ${n} เล่ม)`, `Choose a book to pay (${n} left)`),
  levels: n=>tr(`เลือกวิชาที่จะขึ้น 1 ขั้น (อีก ${n} ขั้น)`, `Advance one discipline by 1 level (${n} left)`),
  'levels in one': n=>tr(`เลือกวิชาที่จะขึ้น ${n} ขั้น`, `Advance one discipline by ${n} ${n===1?'level':'levels'}`),
  key: n=>tr(`ใช้กุญแจเมืองขึ้นขั้น 8 ของ ${DISC[n]} ไหม`, `Use a city key to reach level 8 in ${DISC[n]}?`),
  city: tr('เลือกแผ่นเมือง', 'Choose a city tile'),
  competency: tr('เลือกแผ่น Competency', 'Choose a Competency'),
  palace: tr('เลือกแผ่น Palace', 'Choose a Palace tile'),
  spades: n=>tr('ใช้พลั่ว'+(n?` (เหลือฟรี ${n} อัน)`:''), 'Use spades'+(n?` (${n} free)`:'')),
  neutral: n=>tr(`วาง ${KIND[n]} กลาง`, `Place a neutral ${KIND[n]}`),
  'free guild': tr('เลือก Workshop ที่จะอัปเป็น Guild', 'Choose a Workshop to upgrade to a Guild'),
  downgrade: tr('เลือก School ที่จะเปลี่ยนเป็น Guild', 'Choose a School to downgrade to a Guild'),
  'place guild': tr('วาง Guild ฟรี', 'Place a free Guild'),
  bridge: n=>n===2?tr('เลือกจุดสร้างสะพานขาว','Choose a White Bridge location'):tr('วางสะพาน','Place a bridge'),
  order: tr('ทำส่วนไหนก่อน', 'Which effect goes first?'),
  'tile order': n=>n===6?tr('ให้ Scholar คนสุดท้ายไปที่ไหน','Where should your last Scholar go?'):tr('ทำส่วนไหนก่อน','Which effect goes first?'),
  'lizard workshop': tr('วาง Workshop ฟรี (Lizards)', 'Place a free Workshop (Lizards)'),
  over: tr('จบเกม', 'Game over'),
  'free workshop': tr('วาง Workshop ฟรีบนช่องว่างสีของคุณ', 'Place a free Workshop on empty home terrain'),
  projection: tr('เลือกช่องที่จะวาง Projection', 'Choose a hex for your Projection'),
  'libella tile': tr('เลือกแผ่นของ Libellas', 'Choose a Libellas tile'),
  'future income': n=>tr(`เลือกแผ่นรายได้ของรอบ ${n}`+(n===4?' (แผ่นที่เหลือไปรอบ 6)':''), `Choose income for round ${n}`+(n===4?' (the last tile goes to round 6)':'')),
  'profit side': n=>tr(`เลือกรางวัลเมื่อถึง ${n===3?30:40} VP`, `Choose your reward for reaching ${n===3?30:40} VP`)
};
const asked = (ask, n) => typeof ASK[ask]=='function' ? ASK[ask](n) : ASK[ask]||ask;
const ORDER = {
  0: {first:tr('ใช้พลั่วก่อน แล้วสร้างสะพาน','Use spades before building a bridge'), second:tr('สร้างสะพานก่อน แล้วใช้พลั่ว','Build a bridge before using spades')},
  1: {first:tr('ใช้พลั่วก่อน แล้ววาง Tower','Use spades before placing a Tower'), second:tr('วาง Tower ก่อน แล้วใช้พลั่ว','Place a Tower before using spades')},
  2: {first:tr('ใช้พลั่วของแผ่นเมืองก่อน แล้วใช้โบนัสของ Lizards','Use city tile spades before the Lizards bonus'), second:tr('ใช้โบนัสของ Lizards ก่อน แล้วใช้พลั่วของแผ่นเมือง','Use the Lizards bonus before city tile spades')},
  5: {first:tr('ใช้ผลของ Competency บนกระดานก่อน แล้วสร้างสะพาน','Resolve the Competency before building a bridge'), second:tr('สร้างสะพานก่อน แล้วใช้ผลของ Competency','Build a bridge before resolving the Competency')},
  6: {first:tr('วาง Scholar คนสุดท้ายบน Projection','Place your last Scholar on the Projection'), second:tr('รับ Scholar คนสุดท้ายเข้ามือ','Take your last Scholar into your hand')},
  7: {first:tr('ใช้พลั่วก่อน แล้ววาง Projection','Use spades before placing a Projection'), second:tr('วาง Projection ก่อน แล้วใช้พลั่ว','Place a Projection before using spades')}
};
const SKIP = {
  power:tr('ไม่รับ','Decline power'), key:tr('ไม่ใช้กุญแจ','Keep the key'), spades:tr('หยุดใช้พลั่ว','Stop using spades'),
  bridge:tr('ไม่สร้างสะพาน','Skip the bridge'), projection:tr('ไม่วาง Projection','Skip the Projection'),
  'free guild':tr('ไม่อัป Workshop','Skip the upgrade'), neutral:tr('ไม่วาง','Skip placement'),
  'place guild':tr('ไม่วาง','Skip the Guild'), 'lizard workshop':tr('ไม่วาง','Skip the Workshop'), 'free workshop':tr('ไม่วาง','Skip the Workshop')
};
const CONVERT = {
  'power scholar': tr('5 พลังเป็น Scholar 1 คน','5 power for 1 Scholar'),
  'power tool': tr('3 พลังเป็น 1 เครื่องมือ','3 power for 1 tool'),
  'power coin': tr('1 พลังเป็น 1 เหรียญ','1 power for 1 coin'),
  'scholar tool': tr('Scholar 1 คนเป็น 1 เครื่องมือ','1 Scholar for 1 tool'),
  'tool coin': tr('1 เครื่องมือเป็น 1 เหรียญ','1 tool for 1 coin')
};
const SPECIAL = {
  'special e': tr('แผ่นโบนัส e · 1 พลั่ว','Bonus e · 1 spade'),
  'special f': tr('แผ่นโบนัส f · สร้างสะพาน','Bonus f · Build a bridge'),
  'special g': tr('แผ่นโบนัส g · ขึ้นวิชา 1 ขั้น','Bonus g · Advance 1 science level'),
  'special palace 1': tr('Palace 1 · 2 เครื่องมือ','Palace 1 · 2 tools'),
  'special palace 2': tr('Palace 2 · 2 พลั่ว','Palace 2 · 2 spades'),
  'special palace 3': tr('Palace 3 · เปลี่ยน School เป็น Guild','Palace 3 · Downgrade a School to a Guild'),
  'special palace 4': tr('Palace 4 · อัป Workshop เป็น Guild ฟรี','Palace 4 · Upgrade a Workshop to a Guild for free'),
  'special palace 6': tr('Palace 6 · ขึ้นวิชาเดียว 2 ขั้น','Palace 6 · Advance 2 levels in one discipline'),
  'special palace 13': tr('Palace 13 · 3 เหรียญและหนังสือ 1 เล่ม','Palace 13 · 3 coins and 1 book'),
  'special I1': tr('Deus Ex Machina · 1 พลั่ว','Deus Ex Machina · 1 spade'),
  'special I3': tr('Professors · Scholar 1 คนและ 3 VP','Professors · 1 Scholar and 3 VP'),
  'special C7': tr('Competency C7 · 4 พลัง','Competency C7 · 4 power'),
  'special philosophers': tr('Philosophers · หนังสือ 1 เล่ม','Philosophers · 1 book'),
  'special psychics': tr('Psychics · รับ 5 พลังแล้วเล่นต่อ','Psychics · Gain 5 power and play again'),
  'moles bridge': tr('Moles · สร้างสะพานด้วย 1 เครื่องมือ','Moles · Build a bridge for 1 tool'),
  'special m': tr('แผ่นโบนัส m · วาง Projection','Bonus m · Place a Projection'),
  'special C17': tr('Competency C17 · 1 VP และ 1 เหรียญต่อ Guild','Competency C17 · 1 VP and 1 coin per Guild')
};
let V = null, human = new Set([0]), busy = false, auto = false;


const cap = (x) => x[0].toUpperCase()+x.slice(1);
// `ask` and `n`: the question, and its amount
function th(name, ask = V.ask, n = V.amount){
  if(hexOf(name)||name.startsWith('bridge '))name=name.replace(/[A-I]\d+/g,displayHex);
  const w = name.split(' ');
  if (SPECIAL[name]) return SPECIAL[name];
  const h = w[1];
  switch(w[0]){
    case 'build': return ask=='free workshop'||ask=='lizard workshop'
      ? tr(`สร้าง Workshop ฟรีที่ ${h}`,`Build a free Workshop at ${h}`)
      : tr(`สร้าง Workshop ที่ ${h}`,`Build a Workshop at ${h}`);
    case 'terraform': return tr(`ปรับพื้นที่ ${h} (ยังไม่สร้าง)`,`Terraform ${h} without building`);
    case 'partial': return tr(`ปรับพื้นที่ ${h} บางส่วน`,`Partially terraform ${h}`);
    case 'workshop': return tr(`วาง Workshop ที่ ${h}`,`Place a Workshop at ${h}`);
    case 'tower': return tr(`วาง Tower ที่ ${h}`,`Place a Tower at ${h}`);
    case 'guild': return tr(`อัป Workshop ${h} เป็น Guild`,`Upgrade the Workshop at ${h} to a Guild`);
    case 'school': return tr(`อัป Guild ${h} เป็น School`,`Upgrade the Guild at ${h} to a School`);
    case 'university': return ask=='place' ? tr(`วาง University ที่ ${h}`,`Place a University at ${h}`) : tr(`อัป School ${h} เป็น University`,`Upgrade the School at ${h} to a University`);
    case 'palace': return w[1]=='tile' ? `Palace ${w[2]} · ${PAL[w[2]]}` : tr(`อัป Guild ${h} เป็น Palace`,`Upgrade the Guild at ${h} to a Palace`);
    case 'put':
      if(ask=='projection')return tr(`วาง Projection ที่ ${h}`,`Place a Projection at ${h}`);
      if(ask=='neutral')return tr(`วาง ${KIND[n]} กลางที่ ${h}`,`Place a neutral ${KIND[n]} at ${h}`);
      return tr(`วาง Guild ฟรีที่ ${h}`,`Place a free Guild at ${h}`);
    case 'annex': return tr(`วางส่วนต่อเติมที่ ${h}`,`Place an Annex at ${h}`);
    case 'downgrade': return tr(`เปลี่ยน School ${h} เป็น Guild`,`Downgrade the School at ${h} to a Guild`);
    case 'river': return tr(`ตั้งเมืองข้ามแม่น้ำที่ ${w[2]}`,`Found a city across the river at ${w[2]}`);
    case 'bridge': return `${ask=='bridge'&&n==2 ? tr('สะพานขาว','White Bridge') : tr('สะพาน','Bridge')} ${h}`;
    case 'sail': return tr('เพิ่มระยะเดินเรือ 1 ขั้น','Advance Sailing 1 level');
    case 'terra': return tr('เพิ่มระดับการปรับภูมิประเทศ 1 ขั้น','Advance Terraforming 1 level');
    case 'innovation': return `Innovation ${h} · ${T[h]}`;
    case 'scholar': return tr(`ส่ง Scholar ไป ${cap(w[1])} (+${w[2]} ขั้น)`,`Send a Scholar to ${cap(w[1])} (+${w[2]})`);
    case 'power': return tr('แอ็กชันพลัง ','Power action ')+T[h];
    case 'book': return tr('แอ็กชันหนังสือ ','Book action ')+T[h];
    case 'pass': return h ? tr(`ผ่านแล้วหยิบแผ่น ${h} · ${T[h]}`,`Pass and take bonus ${h} · ${T[h]}`) : tr('ผ่าน','Pass');
    case 'convert':
      if(h=='book')return tr(`แลกหนังสือ ${cap(w[2])} เป็น 1 เหรียญ`,`Trade 1 ${cap(w[2])} book for 1 coin`);
      if(w[2]=='book')return tr(`แลก 5 พลังเป็นหนังสือ ${cap(w[3])}`,`Trade 5 power for 1 ${cap(w[3])} book`);
      return tr('แลก ','Trade ') + CONVERT[h+' '+w[2]];
    case 'tunnel': return tr('ใช้อุโมงค์ (1 เครื่องมือ)','Tunnel (1 tool)');
    case 'flight': return tr('บิน (ใช้ Scholar 1 คน)','Fly (1 Scholar)');
    case 'skip': return SKIP[ask] || tr('ข้าม','Skip');
    case 'yes': return ask=='power' ? tr(`รับ ${n} พลัง (เสีย ${n-1} VP)`,`Accept ${n} power for ${n-1} VP`) : tr('ใช้กุญแจ','Use a key');
    case 'first': case 'second': return ask=='profit side' ? `${n==3?30:40} VP · ${GOAL[n-3][name]}` : ORDER[n][name];
    case 'level': return `${cap(h)} +${ask=='levels in one' ? n : 1}${tr(' ขั้น','')}`;
    case 'gain': return tr(`รับหนังสือ ${cap(h)}`,`Take 1 ${cap(h)} book`);
    case 'pay': return tr(`จ่ายหนังสือ ${cap(h)}`,`Pay with 1 ${cap(h)} book`);
    case 'libella': return `${tr('แผ่น','Tile')} ${h} · ${T[h]}`;
    case 'future': return `${tr('รอบ','Round')} ${n} · ${FUTURE[h]}`;
    case 'city': case 'competency': return `${h} · ${T[h]}`;
    case 'faction': return tr('เลือกเผ่า ','Choose ') + cap(w.slice(1).join(' '));
    case 'display': {
      const s = (V.setup.sets||[]).find(s=>s.display==h);
      return tr(`กระดาน ${cap(h)}`,`${cap(h)} board`) + (s ? ` + ${s.faction} + ${tr('โบนัส','bonus')} ${s.bonus} (${T[s.bonus]})` : '');
    }
    case 'bonus': return `${tr('โบนัส','Bonus')} ${h} · ${T[h]}`;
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
  // I1 can be either an Innovation or a map coordinate. Only describe the
  // tile when buying it, not when building on row I or using a special action.
  const buying=a.name.startsWith('innovation ');
  const detail=set?MORE[set.faction]:(buying || a.name.startsWith('faction ')) && MORE[id];
  const price=buying && typeof innovationPrice==='function' && innovationPrice(id);
  return [th(a.name),price,detail,covered(a.name) && tr('ใช้ Lock Breaker เปิดช่องนี้','Use a Lock Breaker to reopen this space'), back && tr('รับ Scholar บน Projection เข้ามือ','Take the Scholar from the Projection into your hand')].filter(Boolean).join(' · ');
}
const pos = (h) => { const r = h.charCodeAt(0)-65, c = +h.slice(1); return [34+c*48+(r%2)*24, 32+r*42]; };

const FIELD = {rounds:tr('แผ่นคะแนนรอบ','Round scoring tiles'),final:tr('แผ่นคะแนนท้ายเกม','Final scoring tiles'),books:'Book actions',innovations:'Innovations',competencies:'Competencies',palaces:'Palaces',displays:'Planning displays',factions:'Factions',bonus:'Bonus tiles'};
// what the server says in English, mostly about a table typed in by hand
function wrong(e){
  if(EN)return e;
  const m = e.match(/^(\w+): (?:unknown tile (.*)|needs (\d+) different tiles, got (\d+))$/);
  if (m) return `${FIELD[m[1]]}: ` + (m[3] ? `ต้องใส่ ${m[3]} แผ่นที่ไม่ซ้ำกัน (ใส่มา ${m[4]} แผ่น)` : `ไม่มีแผ่น ${m[2]} หรือเป็นแผ่นของภาคเสริมที่ไม่ได้เลือกใช้`);
  return {'the small side is for 2 or 3 players':'กระดาน Mini เล่นได้ 2 หรือ 3 คน','no network loaded':'ยังไม่ได้โหลดโมเดลของบอต','this action is not possible now':'ตอนนี้ทำแบบนั้นไม่ได้ ลองโหลดหน้านี้ใหม่','the game is over':'เกมจบแล้ว'}[e] || e;
}
const color = (q) => css(V.state.players[q].display);
const dot = (q) => `<span class="dot" style="background:${color(q)}"></span>`;
const nm = (q) => { const p = V.state.players[q]; return `${tr("ที่นั่ง","Seat")} ${q+1}` + (p.faction ? ` · ${p.faction}` : ''); };

const SHAPE = {
 workshop:'M-8,8 V-2 L0,-9 L8,-2 V8 Z', guild:'M-11,9 V-3 L-4,-9 L2,-3 H11 V9 Z', school:'M0,-11 A11,11 0 1 1 -0.1,-11 Z',
 university:'M-11,9 V-4 L0,-12 L11,-4 V9 Z M-5,9 V0 H5 V9', palace:'M-12,9 V-9 H-7 V-5 H-3 V-9 H3 V-5 H7 V-9 H12 V9 Z', tower:'M-5,10 V-10 H5 V10 Z', monument:'M-11,10 L0,-13 L11,10 Z'};
const SCHOLAR = 'M-8,-7 L0,-11 L8,-7 L0,-3.5 Z M-3,-4.5 V-3 A3,3 0 0 0 3,-3 V-4.5 L0,-3 Z M-6.5,9.5 C-6.5,3.5 -3.5,1 0,1 C3.5,1 6.5,3.5 6.5,9.5 Z';
// The player dialog copies this markup. Native disclosures keep their touch
// and keyboard behavior even after the copy, without rebinding any handlers.
function ownedTile(label,effect){
  return `<details class="tag"><summary style="cursor:pointer">${label}</summary><div>${effect}</div></details>`;
}
function extras(p){
  const S = V.state, tag = (t, off) => `<span class="tag ${off?'off':''}">${t}</span>`;
  if (!p.projections || S.phase=='draft') return '';
  const none = S.round ? tr('รับแล้ว','Collected') : tr('ยังไม่เลือก','Pending'), n = p.projections.length;
  return (p.locks ? ownedTile(`Lock Breaker × ${p.locks}`, MORE.lock) : '') + (n ? ownedTile(`Projection ${p.projections.map(displayHex).join(', ')} (${tr('เหลือถึงจบเกมเสีย','endgame penalty of')} ${5*n} VP)`, MORE.projection) : '')
   + (p.faction=='libellas' ? `<div>${tr('แผ่นของ Libellas','Libellas tiles')} ${['L1','L2','L3','L4'].map(x=>tag(`${x}: ${T[x]}`, !p.libella.includes(x))).join('')}</div>` : '')
   + (p.faction=='futurists' ? `<div>${tr('แผ่นของ Futurists','Futurists tiles')} ${p.future.map((x,i)=>tag(`${tr('รอบ','Round')} ${2*i+2} · ${FUTURE[x]||none}`, !x && S.round)).join('')}${p.profit.map((x,i)=>tag(`${30+10*i} VP: ${x?GOAL[i][x]:none}`, !x && S.round)).join('')}</div>` : '');
}
function enCount(n,singular){ return `${n} ${singular}${n===1?'':'s'}`; }
function incomeText(i){
  if(EN){
    const items=[enCount(i.coins,'coin'), enCount(i.tools,'tool'), enCount(i.scholars,'Scholar'), `${i.power} power`, enCount(i.books,'book')];
    if(i.levels)items.push(enCount(i.levels,'science level'));
    return 'Next income · '+items.join(', ');
  }
  return `รายได้รอบถัดไป · ${i.coins} เหรียญ, ${i.tools} เครื่องมือ, Scholar ${i.scholars} คน, ${i.power} พลัง, หนังสือ ${i.books} เล่ม` + (i.levels?`, ขึ้นวิชา ${i.levels} ขั้น`:'');
}
function players(){
  const S = V.state;
  $('#players').innerHTML = S.players.map((p,q)=>{
    const i = V.incomes[q], used = new Set(p.used), future = FUTURE[(p.future||[])[(S.round-1)/2]];
    return `<div class="card player ${V.who==q?'turn':''}" style="--c:${color(q)}">
      <div class="row" style="justify-content:space-between"><b>${nm(q)} ${human.has(q)?tr('(คุณ)','(you)'):'(AI)'}</b><span class="big">${p.vp} VP</span></div>
      <div class="muted">${p.display||tr('ยังไม่เลือกกระดาน','No board selected')}${p.passed?tr(' · ผ่านแล้ว',' · Passed'):''}${MORE[p.faction]?` · ${MORE[p.faction]}`:''}</div>
      <div class="row"><span>${tr('เหรียญ','Coins')} <b>${p.coins}</b></span><span>${tr('เครื่องมือ','Tools')} <b>${p.tools}</b></span><span>Scholars <b>${p.scholars}</b></span><span>${tr('พลัง','Power')} <b>${p.bowls.join(' / ')}</b></span></div>
      <div class="row"><span>${tr('หนังสือ','Books')} ${p.books.map((b,d)=>`${DISC[d][0]}${b}`).join(' ')}</span><span>${tr('เดินเรือ','Sailing')} ${p.sail}${p.competencies.includes('C16')?tr(' (+1 จาก C16)',' (+1 from C16)'):''}</span><span>${tr(`พลั่วละ ${3-p.terra} เครื่องมือ`, `${3-p.terra} ${3-p.terra===1?'tool':'tools'} per spade`)}</span></div>
      <div class="row">${p.levels.map((l,d)=>`<span>${DISC[d]} <b>${l}</b></span>`).join('')}</div>
      <div class="muted">${incomeText(i)}${i.vp?`, ${i.vp} VP`:''}${future?` · ${tr('แผ่น Futurists','Futurists tile')} ${future}`:''} · ${tr('กลุ่มใหญ่สุด','Largest network')} ${V.areas[q]}</div>
      <div>
        ${p.palace?ownedTile('Palace '+p.palace+(p.palace_active?'':tr(' · ยังไม่เปิดใช้',' · Inactive')),PAL[p.palace]):''}
        ${p.bonus?ownedTile(tr('โบนัส ','Bonus ')+p.bonus.toUpperCase(),T[p.bonus]):''}
        ${p.competencies.map(c=>ownedTile(c,T[c])).join('')}
        ${p.innovations.map(c=>ownedTile(c+' · '+T[c],MORE[c])).join('')}
        ${p.cities.map(c=>ownedTile(tr('เมือง ','City ')+c,T[c])).join('')}
        ${p.keys?`<span class="tag">${tr('กุญแจ','Keys')} ${p.keys}</span>`:''}
        ${p.annexes?`<span class="tag">${tr('ส่วนต่อเติม','Annexes')} ${p.annexes}</span>`:''}
        ${extras(p)}
      </div>
      ${used.size?`<div class="muted">${tr('ใช้แล้วรอบนี้','Used this round')} · ${[...used].map(u=>(SPECIAL[u]||u)+(V.who==q && again(u) ? tr(' (เปิดใช้อีกได้ด้วย Lock Breaker)',' (reopen with a Lock Breaker)') : '')).join(', ')}</div>`:''}
    </div>`; }).join('');
}
const tile = (id, text, cls='', extra='') => `<span class="tile ${cls}"><b>${id}</b> ${text}${extra}</span>`;
const about = (id) => [T[id],MORE[id]].filter(Boolean).join(' · ');
function tiles(){
  const S = V.state, U = V.setup, t = (id, cls='', extra='') => tile(id, about(id), cls, extra);
  const space = (id, used, name) => t(id, again(name)?'again':used.includes(id)?'used':'', again(name)?` <span class="muted">${tr('ใช้แล้ว เปิดได้ด้วย Lock Breaker','Used · Reopen with a Lock Breaker')}</span>`:'');
  const left = (f) => ` <span class="muted">${tr('เหลือในกองกลาง','Supply remaining')} ${9-S.players.reduce((n,p)=>n+f(p),0)}</span>`;
  const place = (d, r) => `${DISC[['banking','law','engineering','medicine'].indexOf(d)]} +${3-r}${r?` + ${tr(`หนังสือ ${r} เล่ม`,enCount(r,'book'))}`:''}`;
  const innovation = id => {
    const taken=!S.innovations_left.includes(id);
    const cost=!taken && typeof innovationPrice==='function' && innovationPrice(id,[...human][0]);
    const note=taken?tr('มีผู้หยิบแล้ว','Taken'):cost && tr('ราคา · ','Cost · ')+cost;
    return t(id,taken?'used':'',note?` <span class="muted">${note}</span>`:'');
  };
  $('#tiles').innerHTML = `<h2>${tr('คะแนนรอบ','Round scoring')}</h2><div class="tiles">${U.round_tiles.map((r,i)=>t(r, i+1==S.round?'now':i+1<S.round?'done':'', ` <span class="muted">${tr('รอบ','Round')} ${i+1}</span>`)).join('')}${t(U.final_tile,'',` <span class="muted">${tr('รอบ','Round')} 6</span>`)}</div>
  <h2>${tr('แอ็กชันพลังและหนังสือ','Power and book actions')}</h2><div class="tiles">${['P1','P2','P3','P4','P5','P6'].map(p=>space(p,S.used_power,'power '+p)).join('')}${U.book_actions.map(b=>space(b,S.used_book,'book '+b)).join('')}</div>
  <h2>${tr('แผ่นโบนัสที่เปิดอยู่','Available bonus tiles')}</h2><div class="tiles">${Object.entries(S.open_bonus).map(([b,c])=>t(b,'',` <span class="muted"> +${tr(`${c} เหรียญ`,enCount(c,'coin'))}</span>`)).join('')}</div>
  <h2>Competencies</h2><div class="tiles">${Object.entries(U.competencies).map(([c,[d,r]])=>t(c,S.competencies_left[c]?'':'used',` <span class="muted">${place(d,r)} · ${tr('เหลือ','Remaining')} ${S.competencies_left[c]}</span>`)).join('')}</div>
  <h2>Innovations</h2><div class="tiles">${Object.keys(U.innovations).map(innovation).join('')}</div>
  <h2>${tr('แผ่น Palace ที่เหลือ','Available Palace tiles')}</h2><div class="tiles">${S.palaces_left.map(p=>tile(p,PAL[p])).join('')||`<span class="muted">${tr('ไม่มี','None')}</span>`}</div>
  <h2>${tr('แผ่นเมือง','City tiles')}</h2><div class="tiles">${Object.entries(S.cities_left).map(([c,k])=>t(c,k?'':'used',` <span class="muted">${tr('เหลือ','Remaining')} ${k}</span>`)).join('')}</div>
  ${U.expansion?`<h2>${tr('ภาคเสริม Future &amp; Past','Future &amp; Past expansion')}</h2><div class="tiles">${tile('Lock Breaker',MORE.lock,'',left(p=>p.locks))}${tile('Projection',MORE.projection,'',left(p=>p.projections.length))}</div>`:''}`;
}

function displayHex(h){
  const row=MAPS[V.setup.side][h.charCodeAt(0)-65];
  return h[0]+row.slice(0,Number(h.slice(1))+1).replace(/[X~]/g,'').length;
}
