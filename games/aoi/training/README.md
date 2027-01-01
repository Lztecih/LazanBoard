# AOI training

For development on an Apple Silicon Mac with Metal and MPS. Players only need the player build. The source bundle contains the current trainer, evaluation tools and a Metal parity test. Private gameplay logs, active runs and optimizer checkpoints are excluded.

## Prepare the environment

Build the Rust executable and dynamic library using [the AI build instructions](../ai/README.md). From `games/aoi/training` run the following in a shell with Python 3.12 installed.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m aoi.train --help
python -m unittest discover -s tests -p test_metal.py
```

The dependency versions match the development environment. The Metal tests use synthetic inputs. They skip when PyTorch cannot use MPS.

## Start a fresh experiment

```sh
python -m aoi.run --dir runs/first --best '' -- --wide eye=128,d=512,deep=4 --told 5
```

This starts self-play and a new network in `runs/first`. The command chooses the player-row architecture in `aoi/model3.py` and version 5 inputs. It can consume substantial memory and GPU time. You can inspect `train.log`, `selfplay.log` and `train.jsonl` inside the run. The first training batches wait for enough games.

Stop with Control+C, or run `touch runs/first/stop` from a second shell in this folder. Repeat the same training command to resume. The training state is `state.pt`, and the exported inference weights are `net.bin`. The shipped player model does not include optimizer state. This example starts a new run and does not reproduce the original training history.

Promotion is disabled by default in this export. To compare against the shipped champion, copy the champion files into a separate experiment folder before setting `--best`. The evaluator may replace the specified file after a win. Keep experiments out of `../ai/models`.

`aoi/run.py` starts the jobs, `aoi/train.py` updates the model, `aoi/metal.py` contains the optimized trainer kernels, and `aoi/evaluate.py` compares saved networks. The optional `aoi/logs.py` accepts local logs you have permission to use. No downloads are required for self-play.
