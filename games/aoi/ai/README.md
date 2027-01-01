# AOI inference

English · [ภาษาไทย](README.th.md)

[Game guide](../README.md) · [Training](training/README.md) · [Download weights](https://lztecih.github.io/LazanBoard/games/aoi/ai/models/?lang=en)

The browser runs the opponent in a Web Worker using WebAssembly SIMD. It needs no inference server. To play, [open the table](https://lztecih.github.io/LazanBoard/games/aoi/game/ui/?lang=en). The commands below are for development.

## Restore the model

The Git repository stores the weights inside the WebAssembly module. The browser downloads the parts in `ai/web/` in parallel and checks the SHA-256 digest of the assembled module.

From the repository root, unpack the module and weights, then run the engine checks with Node.js 18 or later.

```sh
python3 tools/release_web.py unpack
node tools/web_check.cjs --full
```

The unpacker verifies both files and refuses to overwrite a different local build. The paths below are relative to `games/aoi/`.

| File | Contents |
| --- | --- |
| `game/ui/aoi.wasm` | Browser engine with the model embedded |
| `ai/models/aoi2.bin` | Weights for native inference |
| `ai/models/aoi2.txt` | Training progress. **496M** means 496 million training examples. |
| `ai/models/aoi2.amend` | Optional adjustments. Keep the file even when empty because the web build reads it. |
| `ai/models/go_prior.bin` | A prior for an older architecture. Rust embeds it, but the current AOI 2 network does not use it. |

The network applies the same layers to each player's features and reads the map from each seat. The export contains 4,889,632 parameter values. It omits the auxiliary heads used during training. When replacing the model, keep the weights, label and adjustments together.

The PyTorch trainer calls [`Net3.export`](training/aoi/model3.py) to write `net.bin` in the engine’s native format. The native Rust engine reads the selected weights as `ai/models/aoi2.bin`. The web build embeds that same file in `aoi.wasm`. This path needs no ONNX conversion.

## Rebuild the browser engine

With stable Rust and Cargo installed, run these commands from the repository root after unpacking the weights.

```sh
rustup target add wasm32-unknown-unknown
python3 tools/web.py
node tools/web_check.cjs --full
python3 tools/release_web.py pack
```

The last command writes the parts and their manifest, `games/aoi/ai/web/release.json`. Before committing, remove obsolete `.part` files that the new manifest no longer lists.

## Build on Apple Silicon

Install stable Rust, Cargo and the Xcode Command Line Tools. After unpacking the weights, run `python3 tools/build.py` at the repository root to package the Mac player.

For training or a manual build, run the following from `games/aoi/`. Cargo builds the CLI and the dynamic library the Python trainer needs.

```sh
cargo build --offline --locked --release --manifest-path game/engine/Cargo.toml
game/engine/target/release/aoi serve --net ai/models/aoi2.bin --port 8879
```

Open [http://127.0.0.1:8879](http://127.0.0.1:8879) to use the native engine. The interface checks the numeric address and port to select the backend. Press **Control+C** to stop the server.

The native executable embeds the interface. If you add or remove UI assets, run `python3 tools/embed.py .` at the repository root before rebuilding.

To compare CPU inference against PyTorch reference values on fixed synthetic inputs, run this from `games/aoi/`.

```sh
cargo test --offline --locked --manifest-path game/engine/Cargo.toml --lib cpu_parity
```

## Engine files

| Path under `games/aoi/game/engine/src/` | Purpose |
| --- | --- |
| `state.rs`, `state/`, `map.rs` | Setup, maps, legal moves and scoring |
| `encode.rs`, `relate.rs`, `acts.rs`, `ahead.rs` | Features for the table, players, hexes and actions |
| `net.rs`, `rows.metal`, `ane.m` | Loading weights and running inference on Apple hardware |
| `mcts.rs`, `plan.rs`, `think.rs` | Search and planning |
| `serve.rs` | Local HTTP server |
