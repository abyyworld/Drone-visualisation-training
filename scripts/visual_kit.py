# ruff: noqa
"""Shared look for the project visuals. Draw in 1280x720 units; everything is drawn at 2x and shrunk, so edges are smooth.

    from kit import *
    def draw(s, t):                      # s = Stage, t = seconds
        s.text(640, 80, "same robot, twice", 52, bold=True, anchor="mm")
        s.dot(200, 300, 8, BLUE)
    if __name__ == "__main__": main(draw, seconds=12, name="two_runs", sounds=[(1.0, "tick"), (9.5, "bell")])

  python my_clip.py sheet     12 small frames in one picture (look at this first, it takes seconds)
  python my_clip.py frame 3.2 one full size frame
  python my_clip.py render    name.mp4 (1280x720, 30 fps, with sound), name.webp (960 wide, for the README), name.jpg (still)
Run render through ../render-one so only one render runs on this Mac at a time."""
import sys, math, wave, pathlib, subprocess, numpy as np
from PIL import Image, ImageDraw, ImageFont
W, H, Z = 1280, 720, 2
BG, CARD, LINE, INK, MUTED = (14, 18, 26), (26, 33, 46), (58, 68, 86), (240, 243, 248), (156, 167, 184)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (51, 140, 237), (231, 102, 36), (0, 168, 136), (210, 142, 5), (226, 77, 139), (10, 172, 35), (152, 135, 239), (232, 72, 66)
GOOD, BAD = GREEN, RED
_f = {}
def font(size, bold=False, mono=False):
    k = (round(size * Z), bold, mono)
    if k not in _f: _f[k] = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc" if mono else "/System/Library/Fonts/HelveticaNeue.ttc", k[0], index=1 if bold else 0)
    return _f[k]
def ease(x): x = min(max(x, 0.), 1.); return x * x * (3 - 2 * x)
def ramp(t, a, b): return ease((t - a) / (b - a))                 # 0 before a, 1 after b
def mix(c1, c2, a): return tuple(int(round(p + (q - p) * a)) for p, q in zip(c1[:3], c2[:3]))
class Stage:
    def __init__(self, bg=BG): self.img = Image.new("RGB", (W * Z, H * Z), bg); self.d = ImageDraw.Draw(self.img, "RGBA")
    def _c(self, c, a): return tuple(c[:3]) + (int(255 * min(max(a, 0), 1)),)
    def text(self, x, y, s, size=30, color=INK, bold=False, mono=False, anchor="la", a=1.): self.d.text((x * Z, y * Z), s, font=font(size, bold, mono), fill=self._c(color, a), anchor=anchor)
    def width(self, s, size=30, bold=False, mono=False): return self.d.textlength(s, font=font(size, bold, mono)) / Z
    def rect(self, x, y, w, h, color=CARD, r=0, a=1., outline=None, width=2): self.d.rounded_rectangle([x * Z, y * Z, (x + w) * Z, (y + h) * Z], r * Z, fill=self._c(color, a) if color else None, outline=self._c(outline, a) if outline else None, width=int(width * Z))
    def line(self, pts, color=INK, width=2, a=1.): self.d.line([(p[0] * Z, p[1] * Z) for p in pts], fill=self._c(color, a), width=int(width * Z), joint="curve")
    def dot(self, x, y, r, color=INK, a=1., outline=None, width=2): self.d.ellipse([(x - r) * Z, (y - r) * Z, (x + r) * Z, (y + r) * Z], fill=self._c(color, a) if color else None, outline=self._c(outline, a) if outline else None, width=int(width * Z))
    def poly(self, pts, color, a=1.): self.d.polygon([(p[0] * Z, p[1] * Z) for p in pts], fill=self._c(color, a))
    def paste(self, im, x, y, w=None, h=None): # a PIL picture, placed in 1280x720 units
        w = w or im.width; h = h or im.height * w / im.width; im = im.resize((int(w * Z), int(h * Z)), Image.LANCZOS); self.img.paste(im, (int(x * Z), int(y * Z)), im if im.mode == "RGBA" else None); self.d = ImageDraw.Draw(self.img, "RGBA")
    def chip(self, x, y, s, color=BAD, size=30, a=1.): # label with a filled background, returns its width
        w = self.width(s, size, True) + size * 1.1; self.rect(x, y, w, size * 1.75, color, size * .4, a); self.text(x + w / 2, y + size * .875, s, size, INK, True, anchor="mm", a=a); return w
    def shade(self, a, color=BG): self.rect(-5, -5, W + 10, H + 10, color, 0, a)
    def note(self, s): self.text(28, H - 24, s, 20, MUTED, anchor="ls")          # small honest line, bottom left
    def done(self): return self.img.resize((W, H), Image.LANCZOS)
# ------------------------------------------------------------------ sound: soft, short, made here. No music.
SR = 48000; _r = np.random.default_rng(3)
def _snd(kind):
    t = lambda s: np.arange(int(s * SR)) / SR
    if kind == "tick": x = t(.04); return .22 * np.sin(2 * np.pi * 1500 * x) * np.exp(-x / .006)
    if kind == "pop": x = t(.1); return .4 * np.sin(2 * np.pi * (420 + 900 * x) * x) * np.exp(-x / .025)
    if kind == "thud": x = t(.3); return .7 * np.sin(2 * np.pi * 110 * x * (1 - .3 * x)) * np.exp(-x / .06)
    if kind == "buzz": x = t(.32); return .22 * (np.sign(np.sin(2 * np.pi * 165 * x)) * .4 + np.sin(2 * np.pi * 165 * x)) * np.minimum(x / .006, 1) * np.clip((.32 - x) / .06, 0, 1)
    if kind == "bell": x = t(1.1); return .3 * sum(a * np.sin(2 * np.pi * 1046 * r * x) * np.exp(-x / d) for r, a, d in ((1, .6, .35), (2, .25, .2), (3.01, .12, .1)))
    if kind == "key": x = t(.05); return .25 * _r.normal(size=len(x)) * np.exp(-x / .006)
    raise ValueError(kind)
def sound(events, seconds, path):
    L = np.zeros(int((seconds + 1.5) * SR)); L += .002 * np.convolve(_r.normal(size=len(L)), np.ones(40) / 40, "same")
    for t, k in events: x = _snd(k); i = int(t * SR); L[i:i + len(x)] += x[:max(0, len(L) - i)]
    L = np.tanh(L[:int(seconds * SR)]); L *= .75 / max(np.abs(L).max(), .3); f = int(.05 * SR); L[-f:] *= np.linspace(1, 0, f)
    w = wave.open(str(path), "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((L * 32767).astype("<i2").tobytes()); w.close()
def main(draw, seconds, name, sounds=(), fps=30, out="."):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True); mode = sys.argv[1] if len(sys.argv) > 1 else "sheet"
    def shot(t): s = Stage(); draw(s, t); return s.done()
    if mode == "frame": p = out / f"{name}_frame.png"; shot(float(sys.argv[2])).save(p); print(p); return
    if mode == "sheet":
        S = Image.new("RGB", (4 * 640, 3 * 360))
        for i, t in enumerate(np.linspace(0, seconds - .05, 12)): im = shot(t).resize((640, 360), Image.LANCZOS); ImageDraw.Draw(im).text((8, 4), f"{t:.1f}s", fill="white", font=ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 16)); S.paste(im, ((i % 4) * 640, (i // 4) * 360))
        p = out / f"{name}_sheet.jpg"; S.save(p, quality=88); print(p); return
    n = int(seconds * fps); wav = out / f"{name}.wav"; sound(sounds, seconds, wav); mp4 = out / f"{name}.mp4"; small = []
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-i", str(wav), "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
    for i in range(n):
        im = shot(i / fps); ff.stdin.write(im.tobytes())
        if i % 2 == 0: small.append(im.resize((960, 540), Image.LANCZOS))
        if i == int(n * .92): im.save(out / f"{name}.jpg", quality=90)
    ff.stdin.close(); assert ff.wait() == 0
    small[0].save(out / f"{name}.webp", save_all=True, append_images=small[1:], duration=int(2000 / fps), loop=0, quality=72, method=4); wav.unlink()
    for e in ("mp4", "webp", "jpg"): p = out / f"{name}.{e}"; print(p, round(p.stat().st_size / 1e6, 2), "MB")
