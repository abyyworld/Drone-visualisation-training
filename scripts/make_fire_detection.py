"""media/fire_detection.webp and .mp4: the web app's wildfire model on the computer-made demo clip.

    npm install --no-save playwright-core
    BROWSER=/path/to/chrome-or-brave python3 scripts/make_fire_detection.py render

Needs Python with numpy and pillow, node, ffmpeg and a Chromium browser. The first step
(record_fire_detections.cjs) runs the model on all 500 frames and takes a few minutes.
Set FRAMES=some/folder to keep that output and reuse it. `sheet` and `frame 3.2` also work.
Uses the macOS system fonts named in visual_kit.py.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

from PIL import Image

sys.dont_write_bytecode = True
from visual_kit import INK, MUTED, main  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parent.parent
NAME = "fire_detection"
FRAMES = pathlib.Path(os.environ.get("FRAMES") or tempfile.mkdtemp(prefix="fire_frames_"))
if not (FRAMES / "detections.json").exists():
    subprocess.run(["node", str(REPO / "scripts/record_fire_detections.cjs"), str(FRAMES)], check=True)

run = json.loads((FRAMES / "detections.json").read_text())
truth = json.loads((REPO / "demo/assets/wildfire_demo.truth.json").read_text())["frames"]
fps = run["fps"]
burning = [i for i, f in enumerate(truth) if any(b["cls"] == "fire" for b in f["boxes"])]
marked = [i for i in burning if any(d["label"] == "fire" for d in run["frames"][i])]
smoke_frames = sum(any(b["cls"] == "smoke" for b in f["boxes"]) for f in truth)
smoke_marked = sum(any(d["label"] == "smoke" for d in f) for f in run["frames"])
assert marked, "the model marked nothing: do not make this picture"
assert smoke_marked == 0, "the model now marks smoke: change the words"
numbers = {
    "model": run["model"], "confidence_threshold": run["threshold"], "clip": run["clip"],
    "frames": len(run["frames"]), "frames_with_fire": len(burning), "of_those_marked_fire": len(marked),
    "first_fire_frame_s": burning[0] / fps, "first_marked_s": marked[0] / fps,
    "frames_with_smoke": smoke_frames, "of_those_marked_smoke": smoke_marked,
    "frames_marked_without_fire": sum(bool(f) for i, f in enumerate(run["frames"]) if i not in burning),
}

START, SECONDS, END_CARD = 6.0, 13.0, 9.0  # which part of the 20 s clip is shown
VW, VH = 960, 540


def draw(s, t):
    now = START + t
    image = Image.open(FRAMES / f"{min(int(now * fps), len(run['frames']) - 1):04d}.jpg")
    if now < numbers["first_marked_s"]:
        words = "there is a fire. not marked yet"
    elif t < END_CARD:
        words = "now it marks the fire. not every frame"
    else:
        assert .45 < len(marked) / len(burning) < .55 and not smoke_marked  # the count moves a little between runs
        words = "it caught about half the fire frames. smoke: never"
    s.text(640, 66, words, 46, INK, True, anchor="mm")
    s.paste(image, (1280 - VW) / 2, 122, VW, VH)
    s.text(28, 706, "made-up footage, real detection. the web app's own fire model, on every frame of the clip",
           20, MUTED, anchor="ls")


if __name__ == "__main__":
    media = REPO / "media"
    mode = sys.argv[1] if len(sys.argv) > 1 else "sheet"
    main(draw, seconds=SECONDS, name=NAME, out=media if mode == "render" else FRAMES / "look")
    if mode == "render":
        # moving forest is hard to compress, so the README copy is smaller than the kit's usual one
        small = pathlib.Path(tempfile.mkdtemp(prefix="fire_webp_"))
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(media / f"{NAME}.mp4"), "-vf",
                        "fps=10,scale=832:-1:flags=lanczos", str(small / "%04d.png")], check=True)
        pictures = [Image.open(p).convert("RGB") for p in sorted(small.glob("*.png"))]
        pictures[0].save(media / f"{NAME}.webp", save_all=True, append_images=pictures[1:],
                         duration=100, loop=0, quality=50, method=4)
        shutil.rmtree(small)
        (media / f"{NAME}.jpg").unlink()
        (media / f"{NAME}.json").write_text(json.dumps(numbers, indent=1) + "\n")
    print(json.dumps(numbers, indent=1))
