# LazanBoard

English · [ภาษาไทย](README.th.md)

[LazanBoard](https://lztecih.github.io/LazanBoard/platform/?library&lang=en) is a collection of board games you can play against AI opponents in English or Thai. Each game has its own rules engine, interface, model and training code.

[Play Age of Innovation](https://lztecih.github.io/LazanBoard/games/aoi/game/ui/?lang=en) against three bots. Your first game starts in round one with the buildings already on the map. To draft your own faction or change the number of players, choose **New game**.

| Game | Estimated BGA Elo | 2P | 3P | 4P | 5P | Expansion | Guide |
| --- | ---: | :---: | :---: | :---: | :---: | --- | --- |
| [Age of Innovation](https://lztecih.github.io/LazanBoard/games/aoi/game/ui/?lang=en) | [≈400](games/aoi/README.md#evaluation) | ✅ | ✅ | ✅ | ✅ | [Future & Past](games/aoi/README.md#expansion) | [English](games/aoi/README.md) · [ไทย](games/aoi/README.th.md) |

You take one seat. Bots fill the rest. The developer estimates the AOI bot’s strength at about 400 BGA Elo. This is an unofficial estimate across modes.

## Your first turn

Click a blue outline on the map to see what you can do there. **All actions** also lists moves away from the map, such as sending a Scholar. Review your move and click **Confirm**.

Tap a tile to read its effect. The market shows what an Innovation costs you. On a phone, use **Map**, **Science**, **Market**, **Players** and **Log** to switch views. If you open a second tab, **Play here** moves the game to it.

The first visit downloads about 20 MB. The game and bots run in your browser without an account or extension. Reopen the same link in the same browser profile to continue. **Starting another game replaces your save.**

## Run locally

From the repository root, run `python3 -m http.server 8000 --bind 127.0.0.1` and open [localhost](http://127.0.0.1:8000/). Use a browser that supports WebAssembly SIMD and Web Workers. A desktop screen gives you room to see the map and player boards together.

| Directory | What’s inside |
| --- | --- |
| [platform](platform) | Game catalog |
| [games/aoi/ai/models](games/aoi/ai/models) | Weights and version files. Run `python3 tools/release_web.py unpack` to extract the native model. |
| [games/aoi/game](games/aoi/game) | Rust engine, search and table interface |
| [games/aoi/ai](games/aoi/ai/README.md) | Model weights and build instructions |
| [games/aoi/ai/training](games/aoi/ai/training/README.md) | Training scripts and tests |
| [tools](tools) | WebAssembly export, game checks and Mac packaging |

After editing the table interface, run `python3 tools/stamp_ui.py` and commit the updated cache keys with your changes. Returning players will get the matching scripts and styles.

## License

[PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0) covers the original code and model weights. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) covers the original illustrations. See [LICENSE](LICENSE) for attribution and exclusions.

LazanBoard is an independent fan project with no affiliation to Board Game Arena or the publisher. Third parties retain their rights to their games, names and trademarks.
