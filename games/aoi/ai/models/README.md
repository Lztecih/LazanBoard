# AOI 2 · aoi2.bin

[Download weights](https://lztecih.github.io/LazanBoard/games/aoi/ai/models/?lang=en) · [ดาวน์โหลดโมเดล](https://lztecih.github.io/LazanBoard/games/aoi/ai/models/?lang=th)

The game uses **aoi2.bin**. On GitHub the weights travel inside the [web build](../web/release.json) so you only download them once. To extract them here after cloning, run the command below from the repository root. The source ZIP already includes the file.

โมเดลที่เกมใช้คือ **aoi2.bin** บน GitHub ไฟล์นี้ฝังอยู่ใน[รุ่นเว็บ](../web/release.json) เพื่อให้คนเล่นโหลดครั้งเดียว ถ้าโคลนโปรเจกต์มา ให้รันคำสั่งด้านล่างที่โฟลเดอร์หลัก จะได้ไฟล์ในโฟลเดอร์นี้ ส่วนชุดซอร์ส ZIP มีไฟล์พร้อมใช้แล้ว

```sh
python3 tools/release_web.py unpack
```

| File | English | ไทย |
| --- | --- | --- |
| aoi2.bin | Native Rust weights exported by PyTorch | น้ำหนักที่ส่งออกจาก PyTorch ให้ Rust อ่านโดยตรง |
| aoi2.txt | Number of training examples | จำนวนตัวอย่างที่ฝึก |
| aoi2.amend | Adjustments used with this release | ค่าปรับของรุ่นนี้ |
| go_prior.bin | Prior for an older model | ใช้กับรุ่นเก่า |

[Inference](../README.md) · [การรันโมเดล](../README.th.md) · [Training](../training/README.md) · [การฝึก](../training/README.th.md)
