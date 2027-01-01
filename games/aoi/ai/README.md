# AOI inference

The released model lives in `models/aoi2.bin`. The label in `models/aoi2.txt` tracks training progress. A suffix of M denotes millions of examples, not the number of network parameters. This snapshot uses a shared row per player and a spatial tower. The 4,889,632 exported values exclude the auxiliary training heads.

Keep the files together when updating the model. The Rust build embeds `go_prior.bin` for compatibility with an older architecture. It does not apply that extra prior to the current AOI2 player network. The optional `aoi2.amend` accompanies the model.

## Browser release

The files in `web/` form one WebAssembly module containing the 496M model. The browser downloads them in parallel and verifies the combined SHA-256 digest. The repository stores the weights once. To restore the full module and `models/aoi2.bin` for development, run these commands at the repository root.

```sh
python3 tools/release_web.py unpack
node tools/web_check.cjs --full
```

To rebuild with a stable Rust toolchain, add the `wasm32-unknown-unknown` target, run `python3 tools/web.py`, then `node tools/web_check.cjs --full`. Use `python3 tools/release_web.py pack` to refresh the release manifest and parts. Check for obsolete parts before committing. The web player uses WebAssembly SIMD and a dedicated worker. No inference server is required.

## Build and run on Apple Silicon

Run `python3 tools/release_web.py unpack` at the repository root first. Run `python3 tools/build.py` to package a Mac player, or build the engine manually as follows.

Use a recent stable Rust installation with Cargo and the Xcode Command Line Tools. The Rust crate contains both the rules and the search implementation. From `games/aoi` run

```sh
cargo build --offline --locked --release --manifest-path game/engine/Cargo.toml
game/engine/target/release/aoi serve --net ai/models/aoi2.bin --port 8879
```

Open [localhost](http://localhost:8879) while the server runs. Stop with Control+C. This developer build uses the UI embedded in the crate. After adding or removing UI assets, run `python3 tools/embed.py .` from the repository root before rebuilding.

To run the deterministic CPU parity checks on generated inputs, use

```sh
cargo test --offline --locked --manifest-path game/engine/Cargo.toml --lib cpu_parity
```

## Source map

| Path relative to `game/engine/src/` | Role |
| --- | --- |
| `state.rs`, `state/`, `map.rs` | Moves, scoring, setup and maps |
| `encode.rs`, `relate.rs`, `acts.rs`, `ahead.rs` | Inputs for the table, players, hexes and legal actions |
| `net.rs`, `rows.metal`, `ane.m` | Loading weights and accelerated inference |
| `mcts.rs`, `plan.rs`, `think.rs` | Search and planning |
| `serve.rs` | Local HTTP server |

The exported training code and its setup instructions live in [training](../training/README.md).
