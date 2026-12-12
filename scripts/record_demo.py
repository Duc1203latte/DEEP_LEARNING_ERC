"""Record a backup demo video of the running app (python -m demo.app), driven by Playwright in Chrome.

Steps: upload a video -> choose the number of speakers -> analyse -> transcript (click a row to replay it) ->
timeline -> emotion share -> rename speakers. The browser view is recorded (no sound) and converted to MP4;
screenshots of each step go next to it. A second MP4 (*_with_sound) plays the input video with its real audio first,
then the app recording. Needs: pip install playwright, and Google Chrome (or set --channel chromium).

    python -m demo.app --port 7861
    python scripts/record_demo.py --url http://127.0.0.1:7861 --video outputs/demo_examples/examples/test_dialogue_13.mp4 \
        --speakers 2 --names Roger Phoebe
"""
import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--speakers", default="2")
    ap.add_argument("--names", nargs="*", default=[])
    ap.add_argument("--row", type=int, default=4, help="transcript row (0-based) to click for the replay")
    ap.add_argument("--out", type=Path, default=Path("outputs/demo_backup"))
    ap.add_argument("--channel", default="chrome")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    raw = a.out / "raw"
    shutil.rmtree(raw, ignore_errors=True)
    log, t0 = [], time.perf_counter()

    def step(name, page, pause=2.5):
        page.wait_for_timeout(int(pause * 1000))
        shot = a.out / f"{len(log) + 1:02d}_{name}.png"
        page.screenshot(path=str(shot))
        log.append({"step": name, "t": round(time.perf_counter() - t0, 1), "screenshot": shot.name})
        print(json.dumps(log[-1], ensure_ascii=False), flush=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel=None if a.channel == "chromium" else a.channel, headless=True)
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=str(raw),
                                  record_video_size={"width": 1440, "height": 900})
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(a.url)
        page.get_by_role("button", name="Phân tích cảm xúc").wait_for(timeout=120_000)
        step("open", page)
        page.locator("input[type=file]").first.set_input_files(str(a.video.resolve()))
        page.locator("video").first.wait_for(timeout=60_000)
        step("uploaded", page)
        page.get_by_label("Số người nói").click()
        page.get_by_role("option", name=str(a.speakers), exact=True).click()
        step("speakers", page, 1.5)
        page.get_by_role("button", name="Phân tích cảm xúc").click()
        page.get_by_text("người nói**", exact=False).or_(page.get_by_text("Mô hình:")).first.wait_for(timeout=600_000)
        step("result", page, 3)
        rows = page.locator("table:has(th:has-text('Thời gian')) tbody tr")   # the transcript, not the summary table
        rows.first.wait_for(timeout=60_000)
        rows.nth(min(a.row, rows.count() - 1)).locator("td").nth(3).click()
        page.locator("video").nth(1).wait_for(timeout=60_000)
        step("replay_row", page, 6)
        page.mouse.wheel(0, 500)
        step("transcript_scrolled", page, 3)
        page.mouse.wheel(0, -500)
        page.get_by_role("tab", name="Cảm xúc theo thời gian").click()
        step("timeline", page, 4)
        page.get_by_role("tab", name="Tỉ lệ cảm xúc").click()
        step("share", page, 4)
        if a.names:
            page.get_by_role("tab", name="Đổi tên người nói").click()
            page.wait_for_timeout(800)
            cells = page.locator("table").last.locator("tbody tr")
            for i, name in enumerate(a.names[: cells.count()]):
                cells.nth(i).locator("td").nth(1).dblclick()
                page.keyboard.type(name)
                page.keyboard.press("Enter")
            step("names_typed", page, 1.5)
            page.get_by_role("button", name="Áp dụng tên").click()
            page.wait_for_timeout(1500)
            page.get_by_role("tab", name="Cảm xúc theo thời gian").click()
            step("timeline_renamed", page, 4)
            page.get_by_role("tab", name="Lời thoại").click()
            step("transcript_renamed", page, 4)
        video_path = page.video.path()
        ctx.close()
        browser.close()

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    mp4 = a.out / f"demo_backup_{a.video.stem}.mp4"
    subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", video_path,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(mp4)],
                   check=True, timeout=600)
    # With sound: the input video itself (its real audio) first, then the silent app recording.
    with_sound = a.out / f"demo_backup_{a.video.stem}_with_sound.mp4"
    fit = "scale=1440:900:force_original_aspect_ratio=decrease,pad=1440:900:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=25,format=yuv420p"
    ui_seconds = imageio_ffmpeg.count_frames_and_secs(str(mp4))[1]
    subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(a.video), "-i", str(mp4),
                    "-f", "lavfi", "-t", f"{ui_seconds:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
                    "-filter_complex", f"[0:v]{fit}[v0];[1:v]{fit}[v1];"
                                       "[0:a]aresample=48000,aformat=channel_layouts=stereo[a0];"
                                       "[v0][a0][v1][2:a]concat=n=2:v=1:a=1[v][a]",
                    "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "23", "-c:a", "aac",
                    "-movflags", "+faststart", str(with_sound)], check=True, timeout=900)
    receipt = {"video": mp4.name, "video_with_sound": with_sound.name, "input": str(a.video), "speakers": a.speakers, "names": a.names,
               "seconds": round(time.perf_counter() - t0, 1), "page_errors": errors, "steps": log,
               "note": "Silent browser recording of the real app; emotions come from the SECNet checkpoint in configs/demo.yaml."}
    (a.out / f"demo_backup_{a.video.stem}.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("video", "seconds", "page_errors")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
