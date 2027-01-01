# LazanBoard

Play strategy board games against AI opponents in your browser. The table and the bots run locally. No sign-in, game server or browser extension is required.

**[Play now](https://lztecih.github.io/LazanBoard/)** · [คู่มือภาษาไทย](games/aoi/README.md) · [License](LICENSE)

## Games

| Game | Estimated BGA Elo | 2P | 3P | 4P | 5P | Expansion | Guide |
| --- | --- | :---: | :---: | :---: | :---: | --- | --- |
| [Age of Innovation](https://lztecih.github.io/LazanBoard/games/aoi/game/ui/) | Unrated | ✅ | ✅ | ✅ | ✅ | [Future & Past](games/aoi/README.md#expansion) | [README](games/aoi/README.md) |

Each player count includes one human. The default table seats you with three bots. A check mark indicates a supported player count. No web opponent has a calibrated BGA rating yet. [See the evaluation by player count and game mode](games/aoi/README.md#evaluation).

## เล่นบนเว็บ

1. เปิด [LazanBoard](https://lztecih.github.io/LazanBoard/) ครั้งแรกจะโหลดตัวเกมพร้อม AI ประมาณ 20 MB
2. โต๊ะด่วนเริ่มรอบแรกโดยจัดวางอาคารไว้แล้ว หากต้องการดราฟต์เอง กด **เกมใหม่** เลือกจำนวนผู้เล่น ที่นั่ง และภาคเสริม
3. กดช่องที่มีกรอบฟ้าเพื่อเลือกการเดิน หรือเปิด **แอ็กชันทั้งหมด** ดูตัวเลือกตามกติกา กด **ยืนยัน** แล้วรอให้บอตเล่นตาของตัวเอง
4. เกมบันทึกในเบราว์เซอร์นี้โดยอัตโนมัติ กลับมาที่ลิงก์เดิมเพื่อเล่นต่อ

## Project layout

| Directory | Contents |
| --- | --- |
| [platform](platform) | Game catalog and navigation |
| [games/aoi/game](games/aoi/game) | Rust rules, simulator, native search and the Thai table UI |
| [games/aoi/ai](games/aoi/ai) | Inference weights and model notes |
| [games/aoi/training](games/aoi/training) | Training code and tests |
| [tools](tools) | WebAssembly export, smoke tests and Mac packaging |

To run the web release locally, start `python3 -m http.server 8000 --bind 127.0.0.1` from the repository root, then visit [localhost](http://127.0.0.1:8000/). The browser build uses a Web Worker and WebAssembly SIMD. A desktop browser gives the most room for the map, player boards and science tracks.

Before publishing changes to the table interface, run `python3 tools/stamp_ui.py` and commit the updated cache keys with the UI files. This keeps returning players on the same release as the page.

## License

Original software and weights use [PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0). Original illustrations use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [LICENSE](LICENSE) for attribution, scope and exclusions.

This independent fan project is unaffiliated with Board Game Arena or the game publisher. Third-party names, games and marks remain the property of their respective owners.
