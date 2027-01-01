# Age of Innovation

English · [ภาษาไทย](README.th.md) · [Play](https://lztecih.github.io/LazanBoard/games/aoi/game/ui/?lang=en) · [All games](../../README.md)

The first time you play, you start round one as the Swamp Moles against three bots. Your faction, bonus tile and starting buildings are already in place. Click **ไทย** or **English** at the top of the table to switch languages and resume the same game.

Open **Help** for a quick tour of the controls. On a desktop, the four player boards sit below the map in two rows of two, with yours at the top left.

## How to take a turn

Try clicking **A4** on the opening map. You can build a Workshop or change the terrain without building. Pick a move to see its details. **Back** lets you reconsider. **Confirm** plays it.

A blue outline marks a legal choice. The bots play the other seats and leave your decisions to you. If the game asks for a second choice, such as where to place a bridge, follow the prompt above the board.

| To do this | Where to click |
| --- | --- |
| See every legal move for the current step | **All actions** at the top |
| Fit the map, towers and player boards on screen | **Full table**. Click **Actual size** to zoom back in. |
| Check scoring and science bonuses | A round tile on the left, or **Tiles** in the header |
| Send a Scholar | A +3, +2 or +1 space below a science tower |
| Spend books or power | An action below the map, then the target if prompted |
| Exchange resources | **Conversions**. Confirm one exchange at a time and check the balance on your player card. |
| Check income, tiles or earlier moves | A player card for details, or **Show all** in the move log |
| Finish the round | **Pass**, then choose a bonus tile if asked. The other players can keep taking turns. |
| Take back a move | **Undo** rewinds your last decision and all bot moves since then. Quick start stops at the opening position. |

## Expansion

Open **New game** to set up a table for you and one to four bots. Pick a seat or choose **Random seat**. The setup panel tells you who picks first. Seat 1 always starts round 1.

| Setting | Options |
| --- | --- |
| Draft format | **Standard** offers ready-made sets. **Drafting** goes clockwise for three laps, then reverses for bonuses. **Snake draft** and **Reverse Snake draft** alternate direction, starting with the first or last seat respectively. **Snake draft (bonus last)** saves bonuses for the fourth lap. |
| Expansion | Choose the base game or **Future & Past**. **Mixed** draws from both sets. **More new tiles** includes as many expansion tiles as the table allows. |
| Map | **Auto** uses Mini for two players and Standard for three to five. A three-player table can also use Mini. |

Click **Start game** to use your settings. **Quick start** always opens the same four-player base game and keeps only the bot setting. To check the current table or adjust the bot during play, open **Settings**.

## Save and resume

The browser saves one game per profile on this device. Return to the same site to resume. If you open **New game** by mistake, click **Continue** to return to the table. Once you’ve played a move, starting over asks you to confirm before replacing your save.

A second tab opens in read-only mode. Click **Play here** to move play to that tab. If the first tab is busy, close any open dialog there and wait for the move to finish before trying again.

## Evaluation

The developer estimates the bot’s overall strength at **about 400 BGA Elo**. BGA hasn’t rated the bot. There are no separate Elo estimates by player count or expansion.

The table below compares two versions of the native bot over 1,440 games. The bots swapped seats and used the native planner with 32 simulations per decision. The clearest gain came in the two-player base game, where 496M averaged 3.65 more victory points than 456M. The smaller differences in the other modes leave more uncertainty.

| Mode | Games | Mean VP difference (496M − 456M) ± standard error |
| --- | ---: | ---: |
| Base · 2P | 240 | +3.65 ± 0.97 |
| Base · 3P | 240 | +0.44 ± 1.06 |
| Base · 4P | 240 | +0.49 ± 0.96 |
| Base · 5P | 240 | +0.28 ± 0.87 |
| Future & Past mixed · 2P | 120 | +0.04 ± 1.59 |
| Future & Past mixed · 3P | 120 | +1.30 ± 1.64 |
| Future & Past mixed · 4P | 120 | +0.33 ± 1.40 |
| Future & Past mixed · 5P | 120 | +0.87 ± 1.34 |

These matches measure the score difference between bots. The browser skips the native planner and runs the model on your CPU in a Web Worker. Under **Settings**, choose 2, 8, 24 or 64 simulations per decision. The default is 8.

AOI 2 **496M** has seen 496 million training examples. The exported model has 4,889,632 parameters. See [Model and builds](ai/README.md) and [Training](ai/training/README.md).

## Verification

We checked all 60 combinations of player count, draft and expansion setting. Four complete browser-engine games covered 1,566 decisions. Replaying the move IDs restored each final position exactly. Individual faction interactions may still have bugs.

[License and credits](../../LICENSE)
