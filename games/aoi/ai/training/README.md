# Training the AOI opponent

English · [ภาษาไทย](README.th.md)

[Game guide](../../README.md) · [Run the model](../README.md)

This example trains a new network by playing games against itself on an Apple Silicon Mac. You need Metal and a build of PyTorch with MPS support. You can [play in a browser](https://lztecih.github.io/LazanBoard/games/aoi/game/ui/?lang=en) without installing the trainer.

The release includes the trainer, evaluation tools and a Metal test suite. It leaves out private game logs, active runs and optimizer checkpoints. The public weights are enough to play. To resume the original training run you would also need its saved state.

## Set up the trainer

Follow the [manual build instructions](../README.md#build-on-apple-silicon). The trainer looks for both `aoi` and `libaoi_engine.dylib` in `games/aoi/game/engine/target/release/`.

Run these commands from `games/aoi/ai/training/` with Python 3.12 installed.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m aoi.train --help
python -m unittest discover -s tests -p test_metal.py
```

The requirements file pins the versions used for development. The tests compare Metal kernels with PyTorch operations on synthetic inputs. A skipped Metal test means PyTorch could not use MPS.

## Start a run

In the same shell, use a fresh directory for your first experiment.

```sh
python -m aoi.run --dir runs/first --best '' -- --wide eye=128,d=512,deep=4 --told 5
```

This selects the player-row network in `aoi/model3.py` and input format 5. The trainer waits for enough games to finish before it processes the first batch. Self-play can use substantial memory and GPU time. It needs no game downloads.

| File in `runs/first/` | What to check |
| --- | --- |
| `selfplay.log` | Whether games are finishing |
| `train.log`, `train.jsonl` | Training messages and metrics |
| `state.pt` | Saved training state for resuming this experiment |
| `net.bin` | Latest inference weights for self-play |

Press **Control+C** to stop, or run `touch runs/first/stop` from a second shell in `games/aoi/ai/training/`. Wait for the jobs to exit. To resume, activate the environment and repeat the same training command with the same directory. The launcher reuses the engine it copied into the run. Add `--update` before the standalone `--` to pick up a rebuilt engine.

## Compare checkpoints

The example leaves `--best` empty, so the evaluator never replaces your reference model. To test against the shipped opponent, first copy its files into a separate experiment directory. Point `--best` at the **copy** of `aoi2.bin`. When a challenger wins, the evaluator replaces the weights and writes the accompanying `.txt` label. Keep experiments outside `../models/`.

| File | Role |
| --- | --- |
| `aoi/run.py` | Starts and monitors the jobs |
| `aoi/train.py` | Updates the network and saves checkpoints |
| `aoi/metal.py` | Implements the Metal training kernels |
| `aoi/evaluate.py` | Compares saved networks and can promote a challenger |
| `aoi/logs.py` | Optionally imports local game logs you have permission to use |
