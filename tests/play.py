#!/usr/bin/env python3
"""Play a quick turn on a disposable Boardroom server, then start a fresh draft.

    python tests/play.py --url http://127.0.0.1:18828/games/aoi/game/ui/ --local-assets

Uses the real engine. Do not point this at a server hosting an active game.
Requires Playwright for Python with its Chromium browser.
"""
import argparse
import re
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

UI = Path(__file__).resolve().parents[1] / "games/aoi/game/ui"


def check_table(page, url, local_assets):
    origin = urlsplit(url)
    prefix = origin.path
    errors = []
    calls = []

    def route(request_route):
        target = urlsplit(request_route.request.url)
        if (target.scheme, target.netloc) != (origin.scheme, origin.netloc):
            errors.append("External request " + request_route.request.url)
            request_route.abort()
            return
        if local_assets and target.path.startswith(prefix) and not target.path.startswith("/api/"):
            asset = (UI / (target.path[len(prefix):] or "index.html")).resolve()
            if UI in asset.parents and asset.is_file():
                request_route.fulfill(path=asset)
                return
        request_route.continue_()

    def response_received(response):
        path = urlsplit(response.url).path
        if path.startswith("/api/"):
            calls.append(path)
        if response.status >= 400:
            errors.append(f"{response.status} {path}")

    def api(name):
        return page.expect_response(lambda r: urlsplit(r.url).path == "/api/" + name)

    page.route("**/*", route)
    page.on("pageerror", lambda e: errors.append(e.stack or str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("response", response_received)
    page.set_default_timeout(12_000)
    find = page.locator

    try:
        with api("restore") as initial:
            page.goto(url+"?native&lang=th")
        before = initial.value.json()
        assert before["who"] == 0 and before["ask"] == "main"
        expect(find("#seats .seat")).to_have_count(4)
        expect(find("#actions")).to_be_visible()
        expect(find("#undo")).to_be_disabled()
        expect(find("#status")).to_be_hidden()

        # A4 has several legal actions. The selected action can be cancelled
        # before it reaches Rust. A3 has one action and goes straight to confirm.
        for coord, multi in (("A4", True), ("A3", False)):
            tile = find(f'#board .hex.can[data-h="{coord}"]')
            caption = tile.get_attribute("data-label")
            tile.click()
            if multi:
                find("#dialog [data-choice]").first.click()
            expect(find("#dialog .summary")).to_contain_text(caption)
            find("#dialog .back").click()
            expect(find("#dialog")).to_be_hidden()
        assert "/api/act" not in calls and "/api/ai" not in calls
        print("Map choices and cancellation passed")

        find("#settings").click()
        find("#speed").select_option("0.25")
        find("#save").click()
        tower = find('#towers [data-move="scholar banking 3"]')
        tower.press("Enter")
        expect(find("#dialog .summary")).to_contain_text(re.compile("banking",re.I))
        find("#dialog .back").click()
        tower.click()
        with api("act") as played:
            find("#confirm").click()
        after = played.value.json()
        assert after["ids"][:-1] == before["ids"]
        assert after["log"][-1][:2] == [0, "scholar banking 3"]
        assert after["state"]["players"][0]["levels"][0] == 3
        assert after["who"] != 0

        # The number of CPU decisions varies. Stop at the next human choice,
        # including an optional power prompt, without sending a human move.
        page.wait_for_function(
            "n => V?.ids.length > n && V.who === 0 && !busy",
            arg=len(after["ids"]), timeout=60_000,
        )
        expect(find("#actions")).to_be_visible()
        snapshot = page.evaluate("({ids:V.ids, state:V.state, log:V.log})")
        replies = snapshot["log"][len(after["ids"]):]
        assert replies and all(entry[0] != 0 for entry in replies)
        assert calls.count("/api/act") == 1 and calls.count("/api/ai") == len(replies)
        print("Tower keyboard, click, confirm and AI replies passed", len(replies))

        with api("restore") as reload_result:
            page.reload()
        restored = reload_result.value.json()
        assert all(restored[key] == value for key, value in snapshot.items())
        for lang, label in (("en", "All actions"), ("th", "แอ็กชันทั้งหมด")):
            with api("restore") as switched:
                find("#language").click()
            after_switch = switched.value.json()
            assert all(after_switch[key] == value for key, value in snapshot.items())
            expect(find("html")).to_have_attribute("lang", lang)
            expect(find("#actions")).to_have_text(label)
            expect(find("#start")).to_be_enabled()
            find("#actions").click()
            options = find("#body [data-choice]")
            expect(options).to_have_count(len(after_switch["legal"]))
            choices = sorted(map(int, options.evaluate_all("(els) => els.map(e => e.dataset.choice)")))
            assert choices == sorted(a["id"] for a in after_switch["legal"])
            find("#close").click()
        print("Language switch preserved moves, scores and choices")
        expect(find("#undo")).to_be_enabled()
        with api("undo") as rollback:
            find("#undo").click()
        undone = rollback.value.json()
        assert all(undone[key] == before[key] for key in ("ids", "log", "state"))
        expect(find("#undo")).to_be_disabled()
        expect(tower).to_be_visible()
        print("Saved game reload and undo passed")

        find("#start").click()
        for control, value in (("count", "4"), ("seat", "0"), ("draft", "2"), ("exp", "0")):
            find("#" + control).select_option(value)
        with api("new") as new_game:
            find("#create").click()
        draft = new_game.value.json()
        assert draft["setup"]["players"] == 4 and draft["who"] == 0
        assert draft["ask"] == "draft" and not draft["ids"]
        expect(find("#extras [data-choice]")).to_have_count(len(draft["legal"]))
        find("#extras [data-choice]").first.click()
        expect(find("#confirm")).to_be_visible()
        find("#dialog .back").click()
        expect(find("#status")).to_be_hidden()
        print("Four-player draft passed")
    finally:
        if errors:
            raise AssertionError("Browser errors\n" + "\n".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Local UI URL on a disposable test server")
    parser.add_argument("--local-assets", action="store_true", help="Read current UI files from disk")
    args = parser.parse_args()
    url = urlsplit(args.url)
    if url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"} or url.query or url.fragment:
        parser.error("Use a local http:// URL without a query or fragment")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 940}, service_workers="block")
            check_table(page, args.url.rstrip("/") + "/", args.local_assets)
        finally:
            browser.close()
    print("Boardroom UI smoke test passed")


if __name__ == "__main__":
    main()
