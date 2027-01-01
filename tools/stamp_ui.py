"""Give each public script and stylesheet a cache key based on its contents."""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "games/aoi/game/ui"


def stamp(match, directory):
    filename = match.group(1)
    digest = hashlib.sha256((directory / filename).read_bytes()).hexdigest()[:12]
    return filename + "?v=" + digest


if __name__ == "__main__":
    # Stamp the worker reference before hashing the file that loads it.
    for path in (UI / "browser.js", UI / "index.html", ROOT / "platform/index.html", ROOT / "games/aoi/ai/models/index.html"):
        source = path.read_text(encoding="utf-8")
        result = re.sub(r"""(?<=["'])((?:[./]+(?:platform/)?)?[a-z]+\.(?:js|css))(?:\?v=[a-f0-9]+)?(?=["'])""", lambda m: stamp(m, path.parent), source)
        if source != result:
            path.write_text(result, encoding="utf-8")
