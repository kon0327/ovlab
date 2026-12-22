"""Opt-in acceptance test against a fresh local Playground with --video."""

import argparse
from pathlib import Path
import time

from playwright.sync_api import expect, sync_playwright


def check_gizmo(page):
    def center(selector):
        bounds = page.locator(selector).bounding_box()
        return bounds["x"] + bounds["width"]/2, bounds["y"] + bounds["height"]/2

    def drag(axis, dx, dy):
        x, y = center(f'#gizmo [data-handle="{axis}"] text')
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + dx, y + dy, steps=6)
        expect(page.locator("#frame3")).to_be_visible()

    page.click('#objects [data-id="cream_cheese_1"]')
    hub = '#gizmo [data-handle="xy"]'
    expect(page.locator(hub)).to_be_visible()
    x, y = center(hub)
    page.keyboard.press("Escape")
    expect(page.locator(hub)).to_be_hidden()
    page.mouse.click(x, y)
    expect(page.locator(hub)).to_be_visible()
    expect(page.locator("#poseInfo")).to_have_text("Cream cheese 1")
    count = page.locator("#snapshot option").count()
    z = float(page.input_value("#posZ"))
    drag("z", 0, -40)
    page.keyboard.press("Escape")
    page.mouse.up()
    expect(page.locator("#frame3")).to_be_hidden()
    expect(page.locator("#snapshot option")).to_have_count(count)
    assert float(page.input_value("#posZ")) == z
    drag("z", 0, -45)
    page.mouse.up()
    expect(page.locator("#snapshot option")).to_have_count(count + 1)
    assert float(page.input_value("#posZ")) > z + .05
    x = float(page.input_value("#posX"))
    y = page.input_value("#posY")
    drag("x", -30, 18)
    page.mouse.up()
    expect(page.locator("#snapshot option")).to_have_count(count + 2)
    assert float(page.input_value("#posX")) > x and page.input_value("#posY") == y
    page.keyboard.press("e")
    expect(page.locator("#rotateTool")).to_have_attribute("aria-pressed", "true")
    page.keyboard.down("Shift")
    drag("z", -35, 40)
    expect(page.locator("#poseInfo")).to_contain_text("°")
    page.mouse.up()
    page.keyboard.up("Shift")
    expect(page.locator("#snapshot option")).to_have_count(count + 3)
    page.click("#ground")
    expect(page.locator("#snapshot option")).to_have_count(count + 4)
    assert abs(float(page.input_value("#posZ")) - z) < .005
    page.click("#orbitTool")
    expect(page.locator(hub)).to_be_hidden()
    page.keyboard.press("w")
    expect(page.locator(hub)).to_be_visible()

    page.select_option("#speed", "1")
    page.fill("#limit", "200")
    page.uncheck("#recordVideo")
    page.click("#fullscreen")
    expect(page.locator("#resources")).to_be_visible()
    expect(page.locator("#focusTools #moveTool")).to_be_visible()
    expect(page.locator("#cpuScope")).to_have_text("simulation", timeout=10000)
    page.click("#start")
    expect(page.locator("#phase")).to_have_text("RUNNING")
    expect(page.locator("#priorTitle")).to_contain_text("m002")
    expect(page.locator(hub)).to_be_hidden()
    page.check("#liveMode")
    expect(page.locator(hub)).to_be_visible()
    drag("z", 0, -30)
    page.mouse.up()
    expect(page.locator("#interventions")).to_have_text("1")
    page.click("#pause")
    expect(page.locator("#phase")).to_have_text("PAUSED")
    page.fill("#instruction", "Move back to the plate")
    page.click("#revise")
    expect(page.locator("#pending")).to_contain_text("Queued")
    page.click("#pause")
    expect(page.locator("#phase")).to_have_text("RUNNING")
    page.click("#stop")
    expect(page.locator("#metricTitle")).to_have_text("Last run")
    expect(page.locator("#interventions")).to_have_text("1")
    page.click("#fullscreen")
    expect(page.locator("#resources")).to_be_hidden()
    expect(page.locator("#toolPanel #moveTool")).to_be_visible()


def check_criteria(page):
    page.select_option("#snapshot", "s000")
    page.click("#restore")
    expect(page.locator("#snapshotInfo")).to_contain_text("s000")
    # Restoring s000 removed the first additions. Their IDs must stay reserved.
    for asset, name, z in (("plate", "plate_3", None), ("akita_black_bowl", "akita_black_bowl_3", "1.05")):
        page.click(f'#assets [data-asset="{asset}"]')
        expect(page.locator(f'#objects [data-id="{name}"]')).to_be_visible(timeout=30000)
        page.fill("#posX", "0.29")
        page.fill("#posY", "0")
        if z:
            page.fill("#posZ", z)
        page.click("#move")
        expect(page.locator("#busy")).to_be_hidden()
        expect(page.locator("#error")).to_be_hidden()
    page.click("#editGoal")
    expect(page.locator(".subject")).to_have_value("akita_black_bowl_3")
    expect(page.locator(".target option[value=akita_black_bowl_3]")).to_have_count(0)
    page.select_option(".target", "plate_3")
    page.click(".addGroup")
    page.select_option(".nested .subject", "wooden_cabinet_1_middle_region")
    expect(page.locator(".nested .predicate")).to_have_value("open")
    page.click(".nested .negate")
    page.click(".nested .addCondition")
    page.locator(".nested .predicate").last.select_option("distance")
    page.select_option(".nested .target", "plate_3")
    page.fill(".threshold", "0")
    expect(page.locator("#applyGoal")).to_be_disabled()
    page.fill(".threshold", "5")
    expect(page.locator("#applyGoal")).to_be_enabled()
    page.click("#applyGoal")
    expect(page.locator("#criterion")).to_contain_text("Unmet")
    page.click("#fullscreen")
    expect(page.locator("#focusGoal .measure")).to_contain_text("cm")
    page.click("#start")
    expect(page.locator("#result")).to_contain_text("Success", timeout=15000)
    expect(page.locator("#criterion")).to_contain_text("Already met")
    expect(page.locator("#finalCriteria summary")).to_contain_text("All · Met")
    expect(page.locator("#finalChecks")).to_contain_text("Plate 3")
    page.click("#fullscreen")
    page.click("#remove")
    expect(page.locator("#criterion")).to_contain_text("valid object", timeout=30000)
    page.click('#assets [data-asset="akita_black_bowl"]')
    expect(page.locator('#objects [data-id="akita_black_bowl_4"]')).to_be_visible(timeout=30000)
    expect(page.locator("#criterion")).to_contain_text("valid object")
    expect(page.locator("#start")).to_be_disabled()
    page.click("#editGoal")
    page.click("#manualGoal")
    expect(page.locator("#criterion")).to_have_text("Operator verdict")
    expect(page.locator("#start")).to_be_enabled()


def exercise(port, screenshot, physics=False):
    base = f"http://127.0.0.1:{port}"
    errors, rendered = [], []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 940})
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("websocket", lambda socket: socket.on(
            "framereceived", lambda data: rendered.append(time.monotonic())
            if isinstance(data, bytes) and data[0] == 0 else None))
        page.goto(base)
        expect(page.locator("#busy")).to_be_hidden(timeout=30000)
        expect(page.locator("#snapshot option")).to_have_count(1)
        expect(page.locator("#phase")).to_have_text("EDIT")
        expect(page.locator(".palette #robot")).to_be_visible()
        expect(page.locator("#model optgroup")).to_have_count(0)
        expect(page.locator('#model option[value="preview"]')).to_have_count(0)
        expect(page.locator("#frame0")).to_have_js_property("naturalWidth", 800)
        assert page.request.get(base + "/session", headers={"Origin": "https://example.org"}).status == 403
        assert page.request.get(base + "/reports/unknown.html").status == 404
        duplicate = browser.new_page()
        duplicate.goto(base)
        expect(duplicate.locator("#error")).to_contain_text("Another tab")
        duplicate.close()
        if physics:
            expect(page.locator("#recordVideo")).not_to_be_checked()
            expect(page.locator("#model")).to_have_value("physics")
            expect(page.locator("#instruction")).to_be_editable()
            page.fill("#filter", "bowl")
            expect(page.locator("#assets button")).to_have_count(2)
            page.fill("#filter", "")
            page.select_option("#speed", "max")
            page.fill("#limit", "140")
            if screenshot:
                page.screenshot(path=screenshot, full_page=True)
            page.click("#start")
            expect(page.locator("#phase")).to_have_text("RUNNING")
            expect(page.locator("#phase")).to_have_text("EDIT", timeout=60000)
            expect(page.locator("#steps")).to_have_text("140 / 140")
            expect(page.locator("#recordings")).to_be_hidden()
            expect(page.locator("#p50")).to_have_text("—")
            print("140 steps at Max speed in", page.locator("#elapsed").inner_text())
            page.click('#jog button[data-axis="2"][data-direction="1"]')
            expect(page.locator("#snapshotInfo")).to_contain_text("s002", timeout=10000)
            page.select_option("#robot", "Sawyer")
            expect(page.locator("#snapshotInfo")).to_contain_text("s003", timeout=30000)
            expect(page.locator("#attach")).to_be_disabled()
            page.select_option("#snapshot", "s000")
            page.click("#restore")
            expect(page.locator("#robot")).to_have_value("Mounted Panda", timeout=30000)
            page.check("#previewMode")
            expect(page.locator("#start")).to_have_text("Run preview")
            expect(page.locator("#error")).to_be_hidden()
            assert not errors, errors
            browser.close()
            return
        expect(page.locator("#recordVideo")).to_be_checked()
        expect(page.locator("#videoFps")).to_have_value("5")
        for index, asset in enumerate(("akita_black_bowl", "plate"), 5):
            started = time.monotonic()
            page.click(f'#assets [data-asset="{asset}"]')
            expect(page.locator("#count")).to_have_text(str(index), timeout=30000)
            expect(page.locator("#busy")).to_be_hidden()
            print(f"{asset} applied in {time.monotonic() - started:.2f} s")
        page.fill("#posX", "0.26")
        page.fill("#posY", "0.01")
        page.click("#move")
        expect(page.locator("#snapshotInfo")).to_contain_text("s003")
        page.select_option("#after", "keep_state")
        page.fill("#limit", "80")
        page.click("#start")
        expect(page.locator("#phase")).to_have_text("RUNNING")
        expect(page.locator("#criterion")).to_contain_text("Operator verdict")
        expect(page.locator("#path polyline")).to_have_count(1, timeout=30000)
        page.click("#pause")
        expect(page.locator("#phase")).to_have_text("PAUSED")
        expect(page.locator("#recording")).to_contain_text("paused")
        expect(page.locator("#recordVideo")).to_be_disabled()
        page.fill("#instruction", "Open the top drawer of the cabinet")
        page.click("#revise")
        expect(page.locator("#pending")).to_contain_text("Queued")
        previous = page.locator("#steps").inner_text()
        page.click("#step")
        expect(page.locator("#steps")).not_to_have_text(previous)
        expect(page.locator('#assets [data-asset="plate"]')).to_be_disabled()
        if screenshot:
            page.screenshot(path=screenshot, full_page=True)
        page.click("#pause")
        expect(page.locator("#phase")).to_have_text("RUNNING")
        rendered.clear()
        for _ in range(300):
            if len(rendered) >= 24:
                break
            page.wait_for_timeout(100)
        assert len(rendered) >= 24, "Missing viewport frames"
        print(f"WebSocket viewport {(len(rendered) - 1) / (rendered[-1] - rendered[0]):.2f} fps")
        page.click("#stop")
        expect(page.locator("#report")).to_be_visible(timeout=30000)
        with page.expect_popup() as popup:
            page.click("#report")
        report = popup.value
        expect(report.locator("body")).to_contain_text("Open the top drawer of the cabinet")
        expect(report.locator("body")).to_contain_text("action.variance")
        expect(report.locator("video")).to_have_count(1)
        report.close()
        clip = base + "/reports/m001.mp4"
        data = page.request.get(clip).body()
        assert data[4:8] == b"ftyp"
        partial = page.request.get(clip, headers={"Range": "bytes=0-31"})
        assert partial.status == 206 and partial.body() == data[:32]
        assert page.request.get(clip, headers={"Range": f"bytes={len(data)}-"}).status == 416
        page.click("#playVideo")
        expect(page.locator("#player")).to_be_visible()
        expect(page.locator("#player")).to_have_js_property("videoWidth", 800)
        page.click("#closeReplay")
        with page.expect_download() as download:
            page.click("#downloadVideo")
        assert download.value.path().read_bytes() == data
        page.uncheck("#recordVideo")
        expect(page.locator("#videoFps")).to_be_disabled()
        page.check("#recordVideo")
        page.select_option("#videoFps", "20")
        page.select_option("#speed", "max")
        page.fill("#limit", "10")
        page.click("#start")
        expect(page.locator("#clip")).to_have_value("m002", timeout=30000)
        expect(page.locator("#clip option:checked")).to_contain_text("20 fps")
        page.select_option("#clip", "m001")
        expect(page.locator("#downloadVideo")).to_have_attribute("href", "/reports/m001.mp4")
        page.select_option("#snapshot", "s000")
        page.click("#restore")
        expect(page.locator("#count")).to_have_text("4", timeout=30000)
        check_gizmo(page)
        check_criteria(page)
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth") == 390
        expect(page.locator("#error")).to_be_hidden()
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--physics", action="store_true", help="use a fresh no-model session without video")
    options = parser.parse_args()
    exercise(options.port, options.screenshot, options.physics)
