#!/usr/bin/env python3
"""Build an offline Mac player and ZIP files from this LazanBoard source tree."""
import argparse
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile

sys.dont_write_bytecode = True
from embed import embed, MIME, PUBLIC

ROOT = Path(__file__).resolve().parents[1]
AOI = Path("games/aoi")
ENGINE = AOI / "game/engine"
MODEL = AOI / "ai/models"
WEIGHTS = ["aoi2.bin", "aoi2.amend", "aoi2.txt"]
PLAYER = "LazanBoard-Mac"
LAUNCH = '''#!/bin/zsh
set -eu
cd -- "$(dirname -- "$0")"
echo "LazanBoard  •  http://127.0.0.1:8879"
echo "Press Control+C to stop the server · ปิดเกมด้วย Control+C ในหน้าต่างนี้"
exec ./games/aoi/game/aoi serve --net games/aoi/ai/models/aoi2.bin --port 8879 --open
'''
GUIDE = """LazanBoard for Apple Silicon Macs

Keep the extracted folder together. Double-click Play.command and leave Terminal
open while you play. If the game doesn't open, visit http://127.0.0.1:8879
on the same Mac. Click English in the header to switch languages.

Quick start seats you with three bots. For a custom game, select New game,
set your options and choose Start game. Starting over replaces your save.

Press Control+C in Terminal to stop the server. If port 8879 is busy, check
whether LazanBoard is already running. You don't need Python or Rust to play.
This local build is ad hoc signed and hasn't been notarized by Apple.

LazanBoard สำหรับ Mac รุ่น Apple Silicon

1. แตกไฟล์ LazanBoard-Mac.zip แล้วเก็บทั้งโฟลเดอร์ไว้ด้วยกัน
2. ดับเบิลคลิก Play.command หน้าต่าง Terminal จะเปิดพร้อมหน้าเกมในเบราว์เซอร์
3. ถ้าหน้าเกมเป็นภาษาอังกฤษ ให้กด ไทย ที่แถบบน
4. เล่นโต๊ะด่วนได้เลย หรือกด เกมใหม่ แล้วเลือก เริ่มเกม เกมใหม่จะทับเกมเดิม

ถ้าเบราว์เซอร์ไม่เปิด ให้เข้า http://127.0.0.1:8879 บน Mac เครื่องเดียวกัน
เปิด Terminal ค้างไว้ระหว่างเล่น เมื่อเล่นเสร็จกด Control+C ในหน้าต่างนั้นเพื่อหยุดเกม
ถ้าพอร์ต 8879 ถูกใช้อยู่ ให้ตรวจว่าเปิด LazanBoard ค้างไว้แล้วหรือไม่

AI และหน้ากระดานทำงานบนเครื่อง ไม่ต้องติดตั้ง Python หรือ Rust
ชุดนี้ลงนามแบบ ad hoc สำหรับทดสอบในเครื่อง ยังไม่ผ่านการรับรองจาก Apple
"""


def regular(path):
    if path.is_symlink() or not path.is_file() or path != path.resolve():
        raise RuntimeError(f"Expected a regular file with no symlink ancestors: {path}")
    return path


def sources():
    """Only source and reviewed model names. Exclude export helpers and run data."""
    files = {
        ROOT / "tools/embed.py", ROOT / "tools/build.py",
        ROOT / AOI / "ai/README.md", ROOT / AOI / "ai/training/README.md",
        ROOT / AOI / "ai/training/requirements.txt",
        *(ROOT / ENGINE / name for name in ["Cargo.toml", "Cargo.lock", "build.rs"]),
        *(ROOT / MODEL / name for name in [*WEIGHTS, "go_prior.bin", "index.html", "README.md"]),
    }
    for rel in ("README.th.md", "games/aoi/README.th.md", "games/aoi/ai/README.th.md",
                "games/aoi/ai/training/README.th.md", "README.md", "LICENSE", "LICENSE.md", ".gitignore", "games/aoi/.gitignore"):
        if (ROOT / rel).is_file():
            files.add(ROOT / rel)
    for folder in (ROOT / "tests", ROOT / AOI / "ai/training/aoi", ROOT / AOI / "ai/training/tests"):
        files.update(f for f in folder.glob("*.py") if not f.name.startswith("."))
    for folder, suffixes in [(ROOT / ENGINE / "src", {".m", ".metal", ".rs"}),
                             *((ROOT / p, MIME) for p in PUBLIC)]:
        for f in folder.rglob("*"):
            if f.suffix.lower() in suffixes and not any(s.startswith(".") for s in f.relative_to(folder).parts):
                files.add(f)
    files.update(ROOT / name for name in ('index.html', '.nojekyll', 'tests/responsive.html', 'tools/web.py', 'tools/web_check.cjs', 'tools/release_web.py', 'tools/stamp_ui.py', 'games/aoi/README.md'))
    files.update((ROOT / AOI / 'ai/web').glob('*.part'))
    files.add(ROOT / AOI / 'ai/web/release.json')
    files.add(ROOT / AOI / 'game/ui/aoi.wasm')
    return sorted(regular(path) for path in files)


def archive(path, base, files):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as out:
        for file in sorted(files):
            info = zipfile.ZipInfo(file.relative_to(base.parent).as_posix())
            info.create_system = 3
            mode = 0o755 if file.stat().st_mode & 0o111 else 0o644
            info.external_attr = (stat.S_IFREG | mode) << 16
            out.writestr(info, regular(file).read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=5)
    with zipfile.ZipFile(path) as test:
        if test.testzip() is not None:
            raise RuntimeError(f"Failed archive verification for {path}")


def package(target, destination, release):
    embed(ROOT)
    profile = "release" if release else "quick"
    env = os.environ.copy()
    env[f"CARGO_PROFILE_{profile.upper()}_STRIP"] = "symbols"
    subprocess.run([
        "cargo", "build", "--locked", "--offline", "--bin", "aoi",
        "--manifest-path", str(ROOT / ENGINE / "Cargo.toml"),
        "--target-dir", str(target), "--profile", profile,
    ], cwd=ROOT, check=True, env=env)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".boardroom-stage-", dir=destination) as tmp:
        stage = Path(tmp).resolve()
        game = stage / PLAYER
        exe = game / AOI / "game/aoi"
        exe.parent.mkdir(parents=True)
        shutil.copyfile(regular(target / profile / "aoi"), exe)
        exe.chmod(0o755)
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", "--timestamp=none", str(exe)], check=True)
        subprocess.run(["/usr/bin/codesign", "--verify", "--strict", str(exe)], check=True)
        (game / MODEL).mkdir(parents=True)
        for name in WEIGHTS:
            shutil.copyfile(regular(ROOT / MODEL / name), game / MODEL / name)
        launcher = game / "Play.command"
        launcher.write_text(LAUNCH, encoding="utf-8")
        launcher.chmod(0o755)
        subprocess.run(["/bin/zsh", "-n", str(launcher)], check=True)
        (game / "README.txt").write_text(GUIDE, encoding="utf-8")
        shutil.copyfile(regular(ROOT / "LICENSE"), game / "LICENSE")
        player_files = [f for f in game.rglob("*") if f.is_file()]
        mac_zip = stage / f"{PLAYER}.zip"
        src_zip = stage / "LazanBoard-Source.zip"
        archive(mac_zip, game, player_files)
        archive(src_zip, ROOT, sources())

        # All archives are complete before writing outputs. Leave unrelated local files alone.
        outputs = [(f, destination / f.relative_to(stage)) for f in [*player_files, mac_zip, src_zip]]
        for _, dest in outputs:
            if dest.resolve() != dest or (dest.exists() and not dest.is_file()):
                raise RuntimeError(f"Unsafe output path: {dest}")
        for src, dest in outputs:
            dest.parent.mkdir(exist_ok=True, parents=True)
            os.replace(src, dest)
    print(f"Player: {destination / PLAYER / 'Play.command'}")
    print(f"Archives: {destination / mac_zip.name} and {destination / src_zip.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=ROOT / ENGINE / "target", help="Cargo cache directory")
    parser.add_argument("--output-dir", type=Path, default=ROOT.parent, help="Parent for the player and archives")
    parser.add_argument("--release", action="store_true", help="Enable full link-time optimization (slower build)")
    args = parser.parse_args()
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("Build on Apple Silicon with native Python and Rust")
    package(args.target.resolve(), args.output_dir.resolve(), args.release)
