# Age of Innovation

[เล่นบนเว็บ](https://lztecih.github.io/LazanBoard/games/aoi/game/ui/) · [กลับไปคลังเกม](../../README.md) · [AI](ai/README.md) · [Training](training/README.md)

คุณเล่นหนึ่งที่นั่ง ระบบใช้ AI เดินแทนคู่แข่งเท่านั้น โต๊ะด่วนมีผู้เล่นรวม 4 คน เริ่มหลังจากดราฟต์ เลือกโบนัส และวางอาคารแล้ว หากต้องการจัดกระดานเอง ให้กด **เกมใหม่** ด้านขวาบน

## วิธีเล่นจากหน้ากระดาน

| ตำแหน่ง | วิธีใช้งาน |
| --- | --- |
| ทั้งโต๊ะ | ย่อให้เห็นแผนที่ หอ และบอร์ดผู้เล่นพร้อมกัน กด **ขนาดเดิม** เพื่อกลับไปดูรายละเอียด |
| แถบบน | ดูว่าเป็นตาใครและเกมกำลังรออะไร เลือก **แอ็กชันทั้งหมด** เพื่อดูทุกทางเลือกที่ทำได้ในขั้นนี้ |
| แผนที่ | กดช่องกรอบฟ้า เลือกสร้าง ปรับพื้นที่ หรืออัปเกรด กรอบหมายถึงกดได้ตามกติกา ทุกตัวเลือกมีน้ำหนักเท่ากันบนหน้าจอ |
| แถบคะแนนซ้าย | กดแผ่นรอบเพื่อดูเงื่อนไขทำแต้มและโบนัสวิชา |
| หอ 4 สี | กดช่อง +3, +2 หรือ +1 เพื่อส่ง Scholar ในวิชาที่เลือก |
| ใต้แผนที่ | กด Book หรือ Power ที่ใช้ได้แล้วเลือกผลต่อเนื่องจากแถบบนหรือช่องบนกระดาน |
| แถบแลกทรัพยากร | เลือกการแลกและยืนยันทีละครั้ง ตรวจยอดใหม่ที่การ์ดของคุณ |
| ด้านขวาและล่าง | กดผู้เล่นเพื่อดูทรัพยากร รายได้ และแผ่นที่ถือ กดบันทึกเพื่อดูประวัติ |
| ผ่าน | เลือกแผ่นโบนัสถ้าเกมกำหนด ระบบจะให้ AI ที่เหลือเล่นต่อจนถึงการตัดสินใจของคุณ |
| ย้อนกลับ | กลับไปก่อนการเลือกครั้งล่าสุดของคุณ รวมถึงย้อนสิ่งที่ AI ทำต่อจากนั้นด้วย |

เปิดลิงก์เดิมในเบราว์เซอร์และโปรไฟล์เดิมเพื่อเล่นต่อ มีช่องบันทึกหนึ่งช่อง การเริ่มโต๊ะใหม่จะแทนที่เกมเดิม เกมไม่ซิงก์ข้ามอุปกรณ์

## Expansion

ใน **เกมใหม่** เลือกเกมหลัก หรือ Future & Past แบบผสมหรือเน้นแผ่นใหม่ เลือกวิธีดราฟต์ได้ 5 แบบ รวมถึง Reverse Snake และ Snake แบบเลือกโบนัสทีหลัง ปรับจำนวนผู้เล่นรวมได้ตั้งแต่ 2 ถึง 5 คน

## Evaluation

The opponent uses AOI 2 checkpoint **496M**. This label is a cumulative training counter. The exported network contains 4,889,632 parameter values. Browser inference runs in a Web Worker using a CPU search budget of 2, 8, 24 or 64 simulations per decision. The default is 8. There is no move suggestion mode.

| Mode | Estimated BGA Elo | Native 496M vs 456M · games | Mean VP difference ± SE |
| --- | --- | ---: | ---: |
| Base · 2P | Unrated | 240 | +3.65 ± 0.97 |
| Base · 3P | Unrated | 240 | +0.44 ± 1.06 |
| Base · 4P | Unrated | 240 | +0.49 ± 0.96 |
| Base · 5P | Unrated | 240 | +0.28 ± 0.87 |
| Future & Past mixed · 2P | Unrated | 120 | +0.04 ± 1.59 |
| Future & Past mixed · 3P | Unrated | 120 | +1.30 ± 1.64 |
| Future & Past mixed · 4P | Unrated | 120 | +0.33 ± 1.40 |
| Future & Past mixed · 5P | Unrated | 120 | +0.87 ± 1.34 |

The 1,440 games above are historical internal seat-swapped matches with the native planner using 32 simulations per decision. Positive values favor 496M. The clearest improvement is in two-player base games. The 5P and expansion results remain uncertain. The browser uses a different search budget and omits the native planner. No separate estimate is available for the expansion-heavy setting.

An estimated BGA Elo would require outcomes against opponents with known ratings, separately for each player count and mode. Matching a recorded human move or winning against an older internal checkpoint cannot establish that rating.

## Verification

The release engine was exercised with 2–5 players, all five draft modes and three expansion settings. Four full WebAssembly smoke games covered 1,566 decisions and exact restoration from move IDs. These tests check game progression and replay consistency. They do not certify every faction interaction or rate playing strength.

[License and attribution](../../LICENSE)
