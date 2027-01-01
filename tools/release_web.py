"""Split a compiled web engine for static delivery or restore it for development."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / 'games/aoi'
WEB = HOME / 'game/ui/aoi.wasm'
WEIGHTS = HOME / 'ai/models/aoi2.bin'
DIR = HOME / 'ai/web'
MANIFEST = DIR / 'release.json'
CHUNK = 2160000


def sha(data):
    return hashlib.sha256(data).hexdigest()


def publish():
    code, net = WEB.read_bytes(), WEIGHTS.read_bytes()
    start = code.index(net)
    DIR.mkdir(exist_ok=True)
    names = []
    for i in range(0, len(code), CHUNK):
        part = code[i:i+CHUNK]
        name = f'{sha(part)[:16]}.part'
        (DIR / name).write_bytes(part)
        names.append(name)
    spec = dict(bytes=len(code), sha256=sha(code), files=names,
                model=dict(offset=start, size=len(net), sha256=sha(net)))
    MANIFEST.write_text(json.dumps(spec, indent=2) + '\n')
    print('Release prepared. Remove obsolete parts from the public tree before committing.')


def unpack():
    spec = json.loads(MANIFEST.read_text())
    paths = [DIR / file for file in spec['files']]
    if any(p.resolve().parent != DIR.resolve() for p in paths):
        raise ValueError('Invalid part path')
    data = b''.join(file.read_bytes() for file in paths)
    if sha(data) != spec['sha256']:
        raise ValueError('Web release checksum mismatch')
    meta = spec['model']
    start = meta['offset']
    net = data[start:start + meta['size']]
    if sha(net) != meta['sha256']:
        raise ValueError('Model checksum mismatch')
    for target, buf in ((WEB, data), (WEIGHTS, net)):
        if target.exists() and target.read_bytes() != buf:
            raise ValueError('Refusing to overwrite a different file at ' + str(target))
        if not target.exists():
            target.write_bytes(buf)
    print('Verified web engine and inference weights.')


if __name__ == '__main__':
    if sys.argv[1:] == ['pack']:
        publish()
    elif sys.argv[1:] == ['unpack']:
        unpack()
    else:
        sys.exit('Usage: python3 tools/release_web.py pack|unpack')
