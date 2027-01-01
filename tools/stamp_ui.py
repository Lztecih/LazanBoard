"""Give each public script and stylesheet a cache key based on its contents."""
import hashlib
import re
from pathlib import Path

UI = Path(__file__).resolve().parents[1] / "games/aoi/game/ui"


def stamp(match):
    filename = match.group(1)
    digest = hashlib.sha256((UI / filename).read_bytes()).hexdigest()[:12]
    return filename + "?v=" + digest


if __name__ == "__main__":
    # Stamp the worker reference before hashing the file that loads it.
    for filename in ("browser.js", "index.html"):
        path = UI / filename
        source = path.read_text(encoding="utf-8")
        result = re.sub(r"""(?<=["'])([a-z]+\.(?:js|css))(?:\?v=[a-f0-9]+)?(?=["'])""", stamp, source)
        if source != result:
            path.write_text(result, encoding="utf-8")
