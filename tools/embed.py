#!/usr/bin/env python3
"""Embed Boardroom's public assets in an exported AOI server before cargo build.

Usage: python3 tools/embed.py /path/to/export
Rerun after adding or removing UI assets. Patches only exported server and CLI.
"""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote


MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
PUBLIC = ("platform", "games/aoi/game/ui")
PAGE = 'const PAGE: &str = include_str!("../ui/index.html");'
ASSETS = "// Boardroom embedded assets"
SERVER = "    // Boardroom loopback server"
ANSWER = "    fn answer(&mut self, mut s: TcpStream) -> std::io::Result<()> {"

RESTORE = r'''            "/api/new" | "/api/restore" => {
                if let Some(why) = self.untaught().filter(|_| num("expansion", 0) > 0) {
                    return Err(why.into());
                }
                let restore = path == "/api/restore";
                let seed = q.get("seed").and_then(|x| x.parse().ok());
                if restore && seed.is_none() {
                    return Err("saved game needs a numeric seed".into());
                }
                // A rejected save must not change the game, its search or its RNG.
                let mut rng = seed.map(Rng::new).unwrap_or_else(|| self.rng.clone());
                let setup = read_setup(q, &mut rng)?;
                let initial = State::from_setup(&setup);
                let mut ids = Vec::new();
                if restore {
                    let moves = q.get("moves").ok_or("saved game needs moves")?;
                    let mut probe = initial.clone();
                    let mut legal = Vec::new();
                    if !moves.is_empty() {
                        for (i, value) in moves.split(',').enumerate() {
                            if i >= 4096 || probe.over() {
                                return Err("saved game contains too many moves".into());
                            }
                            let id = value.parse::<u16>().map_err(|_| format!("bad action at move {}", i + 1))?;
                            legal.clear();
                            probe.legal(&mut legal);
                            if !legal.contains(&id) {
                                return Err(format!("illegal action at move {}", i + 1));
                            }
                            probe.apply(id as usize);
                            ids.push(id);
                        }
                    }
                }
                self.rng = rng;
                self.setup = setup;
                self.past = vec![initial];
                self.moves.clear();
                self.tree = None;
                self.tried.clear();
                self.allowed.clear();
                self.aim = None;
                self.courses = Default::default();
                for id in ids {
                    self.act(id as usize);
                }
            }
'''


def add_history(code):
    # Keep the id on the log entry itself, so /undo, /ai and /act stay in sync.
    before = [
        ("struct Said {\n", "struct Said {\n    id: u16,\n"),
        ("Said { name: describe(st, act)", "Said { id: act as u16, name: describe(st, act)"),
        ("        let log = self.moves.iter()", "        let ids: Vec<u16> = self.moves.iter().map(|(_, s, _)| s.id).collect();\n        let log = self.moves.iter()"),
        (r'\"log\":[{}],\"areas\":', r'\"log\":[{}],\"ids\":{ids:?},\"areas\":'),
    ]
    for old, new in before:
        if code.count(new) == 1:
            continue
        if code.count(old) != 1:
            raise ValueError(f"Changed history template: {old}")
        code = code.replace(old, new)
    a = code.index('            "/api/new"')
    b = code.index('            "/api/act" =>', a)
    return code[:a] + RESTORE + code[b:]


def play_only(code):
    # The standalone player runs AI turns but offers no advice API.
    query = '            "/api/think" =>'
    if query in code:
        a = code.index(query)
        b = code.index("            // the AI makes one decision", a)
        code = code[:a] + code[b:]
    old = r'format!("{{{head},\"analysis\":{}}}", self.analysis().0)'
    code = code.replace(old, 'format!("{{{head}}}")')
    if '"/api/think"' in code or 'self.analysis().0' in code:
        raise ValueError("Unexpected advisory interface in server")
    return code


CPU_TURN = '''    /// CPU inference uses the same weights, move encoding and search as the
    /// native CPU evaluator. The accelerator-only final round planner stays off.
    fn cpu_turn(&mut self, effort: Effort) -> usize {
        let net = self.cpu.as_ref().unwrap();
        let (sims, seconds) = match effort {
            Effort::Sims(n) => (n, f32::INFINITY),
            Effort::Time(t) => (((t * 1000.) as usize).clamp(24, MOST), t),
        };
        let params = Params {
            c_scale: self.c_scale,
            top: self.top,
            sims,
            amend: amend::current(),
            ..Params::default()
        };
        let mut state = self.now().clone();
        hide(&mut state, &mut self.rng);
        let mut tree = Search::new(state, params);
        tree.begin(params);
        let start = Instant::now();
        let row_size = net.arch.row();
        loop {
            let leaves = tree.wave(24, 4, &mut self.rng);
            if leaves.is_empty() { break; }
            let mut x = vec![0u16; leaves.len() * row_size];
            for (&id, row) in leaves.iter().zip(x.chunks_exact_mut(row_size)) {
                tree.write_input(id, row);
            }
            let out = bga::cpu::forward(net, &x);
            tree.land(out.chunks_exact(net.arch.out()));
            let elapsed = start.elapsed().as_secs_f32();
            if elapsed >= seconds && tree.root().ready { break; }
            if seconds.is_finite() && elapsed >= 0.05 {
                let estimate = tree.done() as f32 * seconds / elapsed;
                tree.stretch((estimate as usize).max(tree.done() + 1).min(MOST));
            }
        }
        let edge = tree.choose();
        tree.root().edges[edge].act as usize
    }

'''


def fallback(server, cli):
    def patch(code, replacements):
        for old, new in replacements:
            if new in code:
                continue
            if code.count(old) != 1:
                raise ValueError(f"Changed server template: {old}")
            code = code.replace(old, new)
        return code

    server = patch(server, [
        ("pub struct Server {", "pub struct Server {\n    pub cpu: Option<crate::net::Weights>,"),
        ("            gpu,\n            effort,", "            gpu,\n            cpu: None,\n            effort,"),
        ("self.gpu.as_ref().filter(|g| g.arch.exp == 0).map(|_| UNTAUGHT)",
         "self.gpu.as_ref().map(|g| g.arch.exp).or_else(|| self.cpu.as_ref().map(|n| n.arch.exp))\n"
         "            .filter(|&exp| exp == 0).map(|_| UNTAUGHT)"),
        ("            self.gpu.is_some(),", "            self.gpu.is_some() || self.cpu.is_some(),"),
        ("    fn handle(&mut self,", CPU_TURN + "    fn handle(&mut self,"),
        ("                } else if self.gpu.is_some() {",
         "                } else if self.cpu.is_some() {\n                    self.cpu_turn(effort)\n"
         "                } else if self.gpu.is_some() {"),
    ])
    start = cli.index("fn serve(args:")
    end = cli.index("\nfn main()", start)
    body = patch(cli[start:end], [
        ("    let gpu = (!net.is_empty()).then(|| {",
         '    let mut cpu = None;\n    let gpu = (!net.is_empty()).then(|| {'),
        ("        if neural {", '''        if args.iter().any(|a| a == "--cpu") {
            cpu = Some(w);
            return None;
        }
        if neural {'''),
        ("Ok(g) => return g,", "Ok(g) => return Some(g),"),
        ('''        Gpu::new(&w, arg(args, "--batch", 128), arg(args, "--lanes", 3), 4).unwrap()
    });''', '''        match Gpu::new(&w, arg(args, "--batch", 128), arg(args, "--lanes", 3), 4) {
            Ok(g) => Some(g),
            Err(e) => {
                eprintln!("using CPU inference: {e}");
                cpu = Some(w);
                None
            }
        }
    }).flatten();'''),
        ("    s.c_scale =", "    s.cpu = cpu;\n    s.c_scale ="),
    ])
    return server, cli[:start] + body + cli[end:]


# The HTTP parser accepts a bounded GET request. A cross-origin browser cannot
# set X-Boardroom without a CORS preflight, which this server never authorizes.
HTTP = r'''    // Boardroom loopback server
    fn answer(&mut self, mut s: TcpStream) -> std::io::Result<()> {
        let timeout = Some(std::time::Duration::from_secs(5));
        s.set_read_timeout(timeout)?;
        s.set_write_timeout(timeout)?;
        let port = s.local_addr()?.port();
        let mut r = BufReader::new(std::io::Read::take(&s, 65536));
        let mut line = String::new();
        r.read_line(&mut line)?;
        let mut request = line.split_whitespace();
        let method = request.next().unwrap_or("");
        let target = request.next().unwrap_or("");
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        let mut host = None;
        let mut api = false;
        let mut origin_ok = true;
        loop {
            let mut h = String::new();
            if r.read_line(&mut h)? == 0 {
                return Ok(());
            }
            if h == "\r\n" || h == "\n" {
                break;
            }
            let Some((key, value)) = h.split_once(':') else { return Ok(()) };
            let value = value.trim();
            if key.eq_ignore_ascii_case("Host") {
                if host.is_some() { return Ok(()) }
                host = Some(value.to_ascii_lowercase());
            } else if key.eq_ignore_ascii_case("X-Boardroom") {
                api = value == "1";
            } else if key.eq_ignore_ascii_case("Origin") {
                origin_ok &= value == format!("http://127.0.0.1:{port}") || value == format!("http://localhost:{port}");
            }
        }
        let local = host.is_some_and(|v| v == "localhost" || v == "127.0.0.1"
            || v == format!("localhost:{port}") || v == format!("127.0.0.1:{port}"));

        fn send(s: &mut TcpStream, status: &str, mime: &str, body: &[u8], head: bool) -> std::io::Result<()> {
            write!(s, "HTTP/1.1 {status}\r\nContent-Type: {mime}\r\nContent-Length: {}\r\n\
                Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\
                Cross-Origin-Resource-Policy: same-origin\r\nX-Frame-Options: SAMEORIGIN\r\n\
                Referrer-Policy: no-referrer\r\nConnection: close\r\n\r\n", body.len())?;
            if head { Ok(()) } else { s.write_all(body) }
        }
        let head = method == "HEAD";
        if !local || !origin_ok || (path.starts_with("/api/") && !api) {
            return send(&mut s, "403 Forbidden", "text/plain", b"Local requests only", head);
        }
        if method != "GET" && !(head && !path.starts_with("/api/")) {
            return send(&mut s, "405 Method Not Allowed", "text/plain", b"GET required", head);
        }
        if let Some((kind, bytes)) = boardroom_asset(path) {
            return send(&mut s, "200 OK", kind, bytes, head);
        }
        if !path.starts_with("/api/") {
            return send(&mut s, "404 Not Found", "text/plain", b"Not found", head);
        }
        if !matches!(path, "/api/version" | "/api/state" | "/api/new" | "/api/act" | "/api/undo" | "/api/ai" | "/api/restore") {
            return send(&mut s, "404 Not Found", "application/json", br#"{"error":"unknown request"}"#, head);
        }
        let mime = "application/json; charset=utf-8";
        if path == "/api/version" {
            let backend = if self.cpu.is_some() { "CPU" } else if self.gpu.is_some() { "Apple" } else { "heuristic" };
            let reply = format!("{{\"model\":\"{}\",\"has_net\":{},\"backend\":\"{backend}\"}}",
                escape(BOARDROOM_MODEL.trim()), self.gpu.is_some() || self.cpu.is_some());
            return send(&mut s, "200 OK", mime, reply.as_bytes(), false);
        }
        let q: Query = query.split('&')
            .filter_map(|p| p.split_once('='))
            .map(|(k, v)| (decode(k), decode(v)))
            .collect();
        match self.handle(path, &q) {
            Ok(body) => send(&mut s, "200 OK", mime, body.as_bytes(), false),
            Err(e) => send(&mut s, "400 Bad Request", mime,
                format!("{{\"error\":\"{}\"}}", escape(&e)).as_bytes(), false),
        }
    }

    pub fn run(&mut self, port: u16) -> std::io::Result<()> {
        let l = TcpListener::bind(("127.0.0.1", port))?;
        let url = format!("http://{}", l.local_addr()?);
        println!("open {url}");
        std::io::stdout().flush()?;
        if std::env::args_os().any(|arg| arg == "--open") {
            match std::process::Command::new("/usr/bin/open").arg(&url).status() {
                Ok(status) if status.success() => {}
                _ => eprintln!("Open {url} in a browser on this Mac."),
            }
        }
        for s in l.incoming() {
            let t = Instant::now();
            if let Err(e) = s.and_then(|s| self.answer(s)) {
                eprintln!("request failed after {:.1} s: {e}", t.elapsed().as_secs_f64());
            }
        }
        Ok(())
    }
}'''


def checked(path):
    if not path.is_file() or path.resolve() != path:
        raise ValueError(f"Expected regular file with no symlinks: {path}")
    return path


def literal(s):
    if any(ord(c) < 32 for c in s):
        raise ValueError("Control character in file name")
    return json.dumps(s, ensure_ascii=False)


def embed(root):
    root = Path(root).resolve(strict=True)
    src = checked(root / "games/aoi/game/engine/src/serve.rs")
    cli = checked(src.parent / "bin/aoi.rs")
    model = checked(root / "games/aoi/ai/models/aoi2.txt")
    if not model.read_text(encoding="utf-8").strip().isalnum():
        raise ValueError("Invalid model generation")
    paths = []
    for folder in PUBLIC:
        directory = root / folder
        checked(directory / "index.html")
        for path in sorted(directory.rglob("*")):
            if any(part.startswith(".") for part in path.relative_to(directory).parts):
                continue
            if path.is_symlink():
                raise ValueError(f"Cannot embed symlink: {path}")
            if path.is_file() and path.suffix.lower() in MIME:
                paths.append(checked(path))
    lines = [
        ASSETS,
        f'const BOARDROOM_MODEL: &str = include_str!({literal(os.path.relpath(model, src.parent))});',
        "fn boardroom_asset(path: &str) -> Option<(&'static str, &'static [u8])> {",
        "    match path {",
    ]
    for path in paths:
        url = "/" + quote(path.relative_to(root).as_posix(), safe="/-._~")
        names = [url]
        if url == "/platform/index.html":
            names.extend(("/", "/index.html", "/platform/"))
        if url == "/platform/games.js":
            names.append("/games.js")
        if url == "/games/aoi/game/ui/index.html":
            names.append("/games/aoi/game/ui/")
        pattern = " | ".join(map(literal, names))
        ref = literal(os.path.relpath(path, src.parent))
        mime = MIME[path.suffix.lower()]
        lines.append(f'        {pattern} => Some(("{mime}", include_bytes!({ref}))),')
    lines.extend(("        _ => None,", "    }", "}"))
    code = src.read_text(encoding="utf-8")
    start = ASSETS if ASSETS in code else PAGE
    endpoint = SERVER if SERVER in code else ANSWER
    if code.count(start) != 1 or code.count(endpoint) != 1:
        raise ValueError("Unrecognized serve.rs template")
    a = code.index(start)
    b = code.index("\ntype Query =", a)
    c = code.index(endpoint, b)
    d = code.index("\n}", c) + 2
    updated = code[:a] + "\n".join(lines) + "\n" + code[b:c] + HTTP + code[d:]
    updated = play_only(add_history(updated))
    original_cli = cli.read_text(encoding="utf-8")
    updated, updated_cli = fallback(updated, original_cli)
    if original_cli != updated_cli:
        cli.write_text(updated_cli, encoding="utf-8")
    if code != updated:
        src.write_text(updated, encoding="utf-8")
    print(f"Boardroom embedded {len(paths)} public assets in {src}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    embed(parser.parse_args().export)
