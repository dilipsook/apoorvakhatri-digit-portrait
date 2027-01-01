"""
True 4K UHD (2160x3840, 30 fps) cinema digit-mosaic portrait renderer.
Uses akhatri.jpg + audio.m4a with:
  - 320-column supersampled digit master (5120x6432 px!)
  - Multi-pass Leica-grade sharpening & balanced eye candlelight lift
  - Dynamic VS Code intro with compiler scanline & execute flash
  - 3D layered swirling digit blizzard with electric scanfront edge
  - 2-stage OLED optical bloom, subtle diya flame flicker, rising embers,
    diamond catchlight glints on her eyes & bindi, and organic film grain
"""
import math
import os
import subprocess
import sys
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PHOTO_PATH = os.path.join(SCRIPT_DIR, "akhatri.jpg")
AUDIO_PATH = os.path.join(SCRIPT_DIR, "audio.m4a")
OUT_RAW = os.path.join(SCRIPT_DIR, "_tmp_4k_master.mp4")
OUT_FINAL = os.path.join(SCRIPT_DIR, "apoorvakhatri-digit-portrait-4k.mp4")

W, H = 2160, 3840
FPS = 30
DURATION = 20.20
TOTAL_FRAMES = int(round(DURATION * FPS))  # 606

T_CUT = 2.08
T_SETTLE = 5.05
T_ZOOM_START = 7.80

CROP_TOP = 26
EYE_LEFT_N = (542 / 1206, 376 / 1515)
EYE_RIGHT_N = (672 / 1206, 371 / 1515)
EYE_MID = ((EYE_LEFT_N[0] + EYE_RIGHT_N[0]) * 0.5, (EYE_LEFT_N[1] + EYE_RIGHT_N[1]) * 0.5)
BINDI_N = (612 / 1206, 334 / 1515)

DIYAS = [
    (0.325, 0.743, 0.11, 0.0),
    (0.473, 0.805, 0.12, 1.7),
    (0.569, 0.841, 0.14, 3.1),
    (0.695, 0.775, 0.12, 4.5),
    (0.844, 0.758, 0.10, 5.4),
]

FONT_BOLD = r"C:\Windows\Fonts\consolab.ttf"
FONT_REG = r"C:\Windows\Fonts\consola.ttf"
FONT_UI = r"C:\Windows\Fonts\segoeui.ttf"

# True 5K+ supersampled digit master (5120x6432)!
COLS = 320
CELL_PX = 16


def smoothstep(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def ease_in_out_cubic(x):
    t = max(0.0, min(1.0, x))
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def load_and_enhance_photo(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im = im.crop((0, CROP_TOP, im.width, im.height))
    src_w, src_h = im.size
    arr = np.array(im, dtype=np.float32) / 255.0
    lum = 0.48 * arr[:, :, 0] + 0.42 * arr[:, :, 1] + 0.10 * arr[:, :, 2]

    yy, xx = np.mgrid[0:src_h, 0:src_w].astype(np.float32)
    nx, ny = xx / src_w, yy / src_h
    fill_left = np.exp(-(((nx - 0.44) / 0.14) ** 2 + ((ny - 0.255) / 0.12) ** 2))
    fill_eye = np.exp(-(((nx - 0.455) / 0.055) ** 2 + ((ny - 0.248) / 0.042) ** 2))
    lum = np.clip(lum * (1.0 + 0.88 * fill_left + 0.62 * fill_eye), 0.0, 1.0)

    lum8 = np.clip(lum * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    blend = 0.46 * lum + 0.54 * (clahe.apply(lum8).astype(np.float32) / 255.0)

    d_face = ((nx - 0.52) / 0.36) ** 2 + ((ny - 0.26) / 0.30) ** 2
    d_body = ((nx - 0.52) / 0.46) ** 2 + ((ny - 0.58) / 0.30) ** 2
    d_thali = ((nx - 0.58) / 0.42) ** 2 + ((ny - 0.80) / 0.19) ** 2
    mask = np.clip(
        np.exp(-d_face * 0.68) * 1.25
        + np.exp(-d_body * 0.82) * 0.78
        + np.exp(-d_thali * 0.78) * 0.92,
        0.0, 1.0,
    )
    edge_x = np.clip(np.minimum(nx, 1.0 - nx) / 0.08, 0.0, 1.0)
    edge_y = np.clip(np.minimum(ny, 1.0 - ny) / 0.08, 0.0, 1.0)
    mask *= (edge_x * edge_y) ** 0.75

    lifted = np.power(np.clip(blend, 0.0, 1.0), 0.55)
    lifted = np.clip((lifted - 0.18) / 0.82, 0.0, 1.0) * mask

    # Dual-radius Leica-style sharpening
    b1 = cv2.GaussianBlur(lifted, (0, 0), 1.6)
    b2 = cv2.GaussianBlur(lifted, (0, 0), 4.5)
    sharp = np.clip(lifted + 0.75 * (lifted - b1) + 0.35 * (lifted - b2), 0.0, 1.0)

    # Cinema S-curve
    s = np.clip(sharp / max(float(np.percentile(sharp, 99.2)), 0.40), 0.0, 1.0)
    out = np.power(s * s * (3.0 - 2.0 * s) * 0.40 + s * 0.60, 0.84)
    return out, src_w / src_h


def build_digit_sprites(cell_px=CELL_PX):
    sprites = {}
    font_cache = {}
    for ch in "0123456789":
        sprites[ch] = []
        for s_idx in range(6):
            scale = 0.76 + s_idx * 0.105
            px = max(6, int(round(cell_px * scale)))
            if px not in font_cache:
                font_cache[px] = ImageFont.truetype(FONT_BOLD, px)
            tile = Image.new("L", (cell_px, cell_px), 0)
            ImageDraw.Draw(tile).text((cell_px / 2, cell_px / 2), ch, fill=255, font=font_cache[px], anchor="mm")
            sprites[ch].append(np.array(tile, dtype=np.float32) / 255.0)
    return sprites


def build_master_and_particles(gray, aspect):
    rows = int(round(COLS / aspect))
    small = cv2.resize(gray, (COLS, rows), interpolation=cv2.INTER_AREA)
    sprites = build_digit_sprites(CELL_PX)
    master = np.zeros((rows * CELL_PX, COLS * CELL_PX), dtype=np.float32)

    rng = np.random.default_rng(20270101)
    palette = list("1742356908")
    p_nx, p_ny, p_v, p_ch, p_start, p_arrive, p_sx, p_sy, p_amp, p_freq, p_phase = ([] for _ in range(11))

    for r in range(rows):
        ny = (r + 0.5) / rows
        y0 = r * CELL_PX
        for c in range(COLS):
            v = float(small[r, c])
            if v < 0.04:
                continue
            nx = (c + 0.5) / COLS
            x0 = c * CELL_PX
            d_pos = int(np.clip(round(v * 7.8 + rng.normal(0, 1.4)), 0, 9))
            ch = palette[d_pos]
            s_idx = int(np.clip(round(v * 5.0), 0, 5))
            bright = float(np.clip((v ** 0.72) * 1.18, 0.0, 1.0))

            master[y0:y0 + CELL_PX, x0:x0 + CELL_PX] = np.maximum(
                master[y0:y0 + CELL_PX, x0:x0 + CELL_PX],
                sprites[ch][s_idx] * bright,
            )

            if (r % 2 == 0 and c % 2 == 0) and v > 0.07:
                wave = float(np.clip((1.0 - nx) * 0.72 + rng.normal(0, 0.08) + 0.05 * math.sin(ny * 8.0), 0.0, 1.0))
                arrive = T_CUT + 0.88 + wave * (T_SETTLE - T_CUT - 0.88)
                travel = float(rng.uniform(0.88, 1.48))
                p_nx.append(nx); p_ny.append(ny); p_v.append(bright); p_ch.append(int(ch))
                p_start.append(max(T_CUT, arrive - travel)); p_arrive.append(arrive)
                p_sx.append(float(rng.uniform(-0.95, -0.05))); p_sy.append(float(ny + rng.normal(0, 0.24)))
                p_amp.append(float(rng.uniform(0.03, 0.095))); p_freq.append(float(rng.uniform(2.3, 5.0)))
                p_phase.append(float(rng.uniform(0, math.tau)))

    tone_up = np.clip(cv2.resize(small, (COLS * CELL_PX, rows * CELL_PX), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
    master = np.clip(master * 0.96 + (tone_up ** 0.88) * 0.24, 0.0, 1.0)
    master_u8 = np.clip(master * 255.0, 0, 255).astype(np.uint8)

    particles = {
        "nx": np.array(p_nx, np.float32), "ny": np.array(p_ny, np.float32),
        "v": np.array(p_v, np.float32), "ch": np.array(p_ch, np.int32),
        "start": np.array(p_start, np.float32), "arrive": np.array(p_arrive, np.float32),
        "sx": np.array(p_sx, np.float32), "sy": np.array(p_sy, np.float32),
        "amp": np.array(p_amp, np.float32), "freq": np.array(p_freq, np.float32),
        "phase": np.array(p_phase, np.float32),
    }

    swarm_glyphs = []
    fs = ImageFont.truetype(FONT_BOLD, 16)
    for d in range(10):
        t = Image.new("L", (17, 17), 0)
        ImageDraw.Draw(t).text((8.5, 8.5), str(d), fill=255, font=fs, anchor="mm")
        swarm_glyphs.append(np.array(t, np.float32) / 255.0)

    # Rising warm embers around the 5 diyas
    embers = []
    for i in range(90):
        dx, dy, _, _ = DIYAS[i % len(DIYAS)]
        embers.append((
            float(dx + rng.uniform(-0.04, 0.04)),
            float(dy),
            float(rng.uniform(0.35, 0.65)),
            float(rng.uniform(0.032, 0.056)),
            float(rng.uniform(-0.04, 0.04)),
            float(rng.uniform(0.012, 0.026)),
            float(rng.uniform(0, math.tau)),
            float(rng.uniform(2.5, 4.8)),
            float(rng.uniform(0, 1)),
        ))

    print(f"Built 5K+ master mosaic {master_u8.shape[1]}x{master_u8.shape[0]} with {len(p_nx)} swarm particles.", flush=True)
    return master_u8, particles, swarm_glyphs, embers


def build_vscode_assets():
    code_lines = [
        [("<!doctype html>", "#808080")],
        [("<html ", "#569cd6"), ('lang="en"', "#ce9178"), (">", "#808080")],
        [("<title>", "#569cd6"), ("Smile — Digits 4K", "#d4d4d4"), ("</title>", "#569cd6")],
        [("const ", "#569cd6"), ("PHOTO ", "#4fc1ff"), ("= ", "#d4d4d4"), ("'akhatri.jpg'", "#ce9178"), (";", "#d4d4d4")],
        [("const ", "#569cd6"), ("RES   ", "#4fc1ff"), ("= ", "#d4d4d4"), ("'2160x3840 4K'", "#ce9178"), (";", "#d4d4d4")],
        [("const ", "#569cd6"), ("COLS  ", "#4fc1ff"), ("= ", "#d4d4d4"), ("320", "#b5cea8"), (";  // 5K+ supersampled master", "#6a9955")],
        [("const ", "#569cd6"), ("DIYAS ", "#4fc1ff"), ("= ", "#d4d4d4"), ("5", "#b5cea8"), (";    // warm candlelight emitters", "#6a9955")],
        [("const ", "#569cd6"), ("MAP   ", "#4fc1ff"), ("= [", "#d4d4d4")],
    ]
    rng = np.random.default_rng(7)
    colors = ["#b5cea8", "#ce9178", "#4fc1ff", "#dcdcaa", "#c586c0", "#569cd6", "#d4d4d4"]
    for i in range(74):
        if i % 8 == 3:
            code_lines.append([("    // the window reflection & eye catchlight", "#6a9955")])
        elif i % 10 == 6:
            code_lines.append([("    // Leica dual-radius sharpening pass", "#6a9955")])
        else:
            segs = [("    ", "#d4d4d4")]
            for _ in range(9):
                segs.append(("".join(str(x) for x in rng.integers(0, 10, 6)) + " ", colors[int(rng.integers(0, len(colors)))]))
            code_lines.append(segs)

    line_h = 64
    sh = max(H * 2, len(code_lines) * line_h + 600)
    code_im = Image.new("RGB", (W - 148, sh), (24, 24, 26))
    d = ImageDraw.Draw(code_im)
    fc = ImageFont.truetype(FONT_REG, 42)
    fl = ImageFont.truetype(FONT_REG, 36)
    for idx, segs in enumerate(code_lines):
        y = 50 + idx * line_h
        d.text((28, y + 4), f"{idx + 1:3d}", fill=(100, 100, 108), font=fl)
        x = 148
        for txt, col in segs:
            d.text((x, y), txt, fill=col, font=fc)
            x += d.textlength(txt, font=fc)
    code_np = np.array(code_im, np.uint8)

    vs = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    vd = ImageDraw.Draw(vs)
    fu = ImageFont.truetype(FONT_UI, 40)
    fs = ImageFont.truetype(FONT_UI, 32)
    vd.rectangle([0, 0, W, 128], fill=(30, 30, 32, 255))
    vd.ellipse([48, 44, 84, 80], fill=(255, 95, 86, 255))
    vd.ellipse([108, 44, 144, 80], fill=(255, 189, 46, 255))
    vd.ellipse([168, 44, 204, 80], fill=(39, 201, 63, 255))
    vd.text((W // 2, 64), "apoorvakhatri-digits — index.html  (4K UHD)", fill=(185, 185, 192, 255), font=fu, anchor="mm")
    vd.rectangle([0, 128, W, 236], fill=(37, 37, 40, 255))
    vd.rectangle([148, 128, 600, 236], fill=(24, 24, 26, 255))
    vd.rectangle([148, 128, 600, 134], fill=(0, 122, 204, 255))
    vd.text((210, 182), "index.html", fill=(238, 238, 242, 255), font=fu, anchor="lm")
    vd.rectangle([148, 236, W, 310], fill=(24, 24, 26, 255))
    vd.text((190, 273), "apoorvakhatri-digits  >  index.html  >  <script type=\"module\">", fill=(140, 140, 148, 255), font=fs, anchor="lm")
    vd.rectangle([0, 128, 148, H], fill=(32, 32, 35, 255))

    br = Image.new("RGBA", (W, 210), (0, 0, 0, 0))
    bd = ImageDraw.Draw(br)
    bd.rectangle([0, 0, W, 106], fill=(24, 24, 26, 255))
    bd.ellipse([44, 36, 76, 68], fill=(255, 95, 86, 255))
    bd.ellipse([96, 36, 128, 68], fill=(255, 189, 46, 255))
    bd.ellipse([148, 36, 180, 68], fill=(39, 201, 63, 255))
    bd.rounded_rectangle([226, 20, 820, 106], radius=24, fill=(40, 40, 44, 255))
    bd.text((290, 63), "Smile — Digits", fill=(235, 235, 240, 255), font=fs, anchor="lm")
    bd.rectangle([0, 106, W, 210], fill=(40, 40, 44, 255))
    bd.rounded_rectangle([48, 124, W - 48, 192], radius=34, fill=(24, 24, 27, 255))
    bd.text((104, 158), "https://dilipsook.github.io/apoorvakhatri-digit-portrait/", fill=(195, 195, 204, 255), font=fs, anchor="lm")

    return code_np, np.array(vs, np.uint8), np.array(br, np.uint8)


def add_diamond_glint(frame_f, x, y, radius, alpha):
    if alpha < 0.02 or radius < 2:
        return
    r = int(round(radius))
    x0, y0 = max(0, int(x) - r), max(0, int(y) - r)
    x1, y1 = min(W, int(x) + r + 1), min(H, int(y) + r + 1)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - x
    dy = yy - y
    core = np.exp(-((dx * dx + dy * dy) / max(1.0, (radius * 0.24) ** 2)))
    hray = np.exp(-(dy * dy) / 3.0) * np.exp(-np.abs(dx) / (radius * 0.55))
    vray = np.exp(-(dx * dx) / 3.0) * np.exp(-np.abs(dy) / (radius * 0.55))
    g = np.clip(core + 0.85 * (hray + vray), 0.0, 1.0) * alpha
    for c, m in enumerate((0.99, 0.995, 1.01)):
        frame_f[y0:y1, x0:x1, c] = np.clip(frame_f[y0:y1, x0:x1, c] + g * m, 0.0, 1.0)


def main():
    t0 = time.time()
    print("Loading & enhancing akhatri.jpg for TRUE 4K (2160x3840)...", flush=True)
    gray, aspect = load_and_enhance_photo(PHOTO_PATH)
    master_u8, particles, swarm_glyphs, embers = build_master_and_particles(gray, aspect)
    code_np, vs_chrome, br_chrome = build_vscode_assets()

    # Pre-build subtle radial vignette & deterministic film grain tile
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vig = 1.0 - 0.30 * np.clip(np.sqrt(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2), 0.0, 1.0) ** 2
    rng_g = np.random.default_rng(123)
    grain_tile = rng_g.normal(0, 0.011, (512, 512)).astype(np.float32)

    # Precompute diya glow stamp (small Gaussian patch scaled dynamically)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-i", AUDIO_PATH,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "23",
        "-maxrate", "20M", "-bufsize", "40M",
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "5.1",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        "-movflags", "+faststart",
        OUT_FINAL,
    ]
    ff_log = os.path.join(SCRIPT_DIR, "_ffmpeg_4k.log")
    print(f"Rendering {TOTAL_FRAMES} TRUE 4K frames -> {OUT_FINAL}", flush=True)
    with open(ff_log, "wb") as logf:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=logf)
        for i in range(TOTAL_FRAMES):
            t = i / FPS
            if t < T_CUT:
                frame = np.full((H, W, 3), 24, dtype=np.uint8)
                prog = t / T_CUT
                max_scroll = max(0, code_np.shape[0] - (H - 310))
                sy = int(round(ease_in_out_cubic(prog) * min(max_scroll, 2800)))
                crop = code_np[sy:sy + (H - 310), :, :].copy()
                # Compiler scanline sheen
                scan_y = int((t * 1100) % crop.shape[0])
                y0, y1 = max(0, scan_y - 70), min(crop.shape[0], scan_y + 70)
                if y1 > y0:
                    w = (1.0 - np.abs(np.arange(y0, y1) - scan_y) / 70.0)[:, None, None] * 0.14
                    crop[y0:y1] = np.clip(crop[y0:y1].astype(np.float32) + w * 220, 0, 255).astype(np.uint8)
                frame[310:310 + crop.shape[0], 148:148 + crop.shape[1]] = crop
                a = vs_chrome[:, :, 3:4].astype(np.float32) / 255.0
                frame = (frame.astype(np.float32) * (1 - a) + vs_chrome[:, :, :3].astype(np.float32) * a).astype(np.uint8)
                if t > T_CUT - 0.18:
                    u = (t - (T_CUT - 0.18)) / 0.18
                    flash = math.sin(u * math.pi) * 0.24
                    ff = frame.astype(np.float32) * (1.0 - u ** 1.7) + flash * 255.0
                    frame = np.clip(ff, 0, 255).astype(np.uint8)
                proc.stdin.write(frame.tobytes())
            else:
                base_w = 2048.0
                base_h = base_w / aspect
                if base_h > 2860.0:
                    base_h = 2860.0
                    base_w = base_h * aspect
                z_p = smoothstep(T_ZOOM_START, DURATION, t)
                sway_x = math.sin(t * 0.72) * (12.0 + z_p * 16.0)
                sway_y = math.cos(t * 0.56) * (8.0 + z_p * 12.0)
                zoom = (1.0 + 2.95 * (z_p ** 1.32)) * (1.0 + 0.005 * math.sin(t * 1.4))
                cx = W * 0.5 + sway_x
                cy = H * 0.515 + sway_y
                fx = 0.5 + (EYE_MID[0] - 0.5) * ease_in_out_cubic(z_p)
                fy = 0.5 + (EYE_MID[1] - 0.5) * ease_in_out_cubic(z_p)
                draw_w = base_w * zoom
                draw_h = base_h * zoom
                left = cx - fx * draw_w
                top = cy - fy * draw_h

                mh, mw = master_u8.shape
                sx = draw_w / mw
                sy = draw_h / mh
                M = np.array([[sx, 0.0, left], [0.0, sy, top]], dtype=np.float32)
                interp = cv2.INTER_AREA if sx < 1.0 else cv2.INTER_CUBIC
                warped = cv2.warpAffine(master_u8, M, (W, H), flags=interp, borderValue=0).astype(np.float32) / 255.0

                if t < T_SETTLE + 0.14:
                    settle_p = (t - (T_CUT + 0.88)) / (T_SETTLE - T_CUT - 0.88)
                    xx_n = (np.arange(W, dtype=np.float32) - left) / max(draw_w, 1.0)
                    reveal_edge = 1.12 - settle_p * 1.28
                    mask_w = np.clip((xx_n - reveal_edge) / 0.14, 0.0, 1.0)
                    if t > T_SETTLE - 0.25:
                        bf = smoothstep(T_SETTLE - 0.25, T_SETTLE + 0.14, t)
                        mask_w = mask_w * (1 - bf) + bf
                    canvas_f = warped * mask_w[None, :]

                    # Electric scanfront glint
                    edge_px = left + reveal_edge * draw_w
                    if 0 < edge_px < W:
                        e0, e1 = max(0, int(edge_px) - 80), min(W, int(edge_px) + 45)
                        ew = (1.0 - np.abs(np.arange(e0, e1) - edge_px) / 80.0).clip(0, 1)[None, :] * 0.22
                        canvas_f[:, e0:e1] = np.clip(canvas_f[:, e0:e1] + ew, 0, 1)

                    # Fast vectorized swarm stamp
                    st, ar = particles["start"], particles["arrive"]
                    active = (t >= st) & (t < ar + 0.06)
                    if np.any(active):
                        idx = np.nonzero(active)[0]
                        u = np.clip((t - st[idx]) / np.maximum(ar[idx] - st[idx], 1e-4), 0.0, 1.0)
                        e = 1.0 - (1.0 - u) ** 4
                        sw = (1.0 - e) * particles["amp"][idx] * np.sin(u * particles["freq"][idx] * math.pi + particles["phase"][idx])
                        px = np.round(left + (particles["sx"][idx] + (particles["nx"][idx] - particles["sx"][idx]) * e) * draw_w).astype(np.int32)
                        py = np.round(top + (particles["sy"][idx] + (particles["ny"][idx] - particles["sy"][idx]) * e + sw) * draw_h).astype(np.int32)
                        val = particles["v"][idx] * (0.45 + 0.70 * np.clip(u * 3.5, 0, 1))
                        chs = particles["ch"][idx]
                        inb = (px >= 9) & (px < W - 9) & (py >= 9) & (py < H - 9)
                        for j in np.nonzero(inb)[0]:
                            cxp, cyp = int(px[j]), int(py[j])
                            g = swarm_glyphs[int(chs[j])]
                            patch = canvas_f[cyp - 8:cyp + 9, cxp - 8:cxp + 9]
                            np.maximum(patch, g * float(val[j]), out=patch)
                else:
                    canvas_f = warped
                    # Gentle specular shimmer sweep
                    wc = (t * 0.22) % 1.0
                    wx = left + (-0.25 + wc * 1.5) * draw_w
                    sw_w = int(draw_w * 0.14)
                    x0, x1 = max(0, int(wx) - sw_w), min(W, int(wx) + sw_w)
                    if x1 > x0:
                        g_x = (1.0 - np.abs(np.arange(x0, x1) - wx) / max(1, sw_w))[None, :] * 0.08
                        canvas_f[:, x0:x1] = np.clip(canvas_f[:, x0:x1] * (1.0 + g_x * 1.4), 0.0, 1.0)

                # 2-stage optical cinema bloom
                b_tight = cv2.GaussianBlur(canvas_f, (0, 0), 9.0)
                b_wide = cv2.GaussianBlur(cv2.resize(canvas_f, (W // 2, H // 2)), (0, 0), 18.0)
                b_wide = cv2.resize(b_wide, (W, H), interpolation=cv2.INTER_LINEAR)
                canvas_f = np.clip(canvas_f + 0.20 * b_tight + 0.18 * b_wide, 0.0, 1.0)

                # Vignette + micro OLED film grain
                gox, goy = (i * 17) % 512, (i * 29) % 512
                g_rolled = np.roll(np.roll(grain_tile, gox, axis=1), goy, axis=0)
                gy_rep = np.tile(g_rolled, (H // 512 + 1, W // 512 + 1))[:H, :W]
                canvas_f = np.clip(canvas_f * vig + gy_rep, 0.0, 1.0)

                frame_f = np.stack([
                    np.clip(canvas_f * 0.99, 0.0, 1.0),
                    np.clip(canvas_f * 0.995, 0.0, 1.0),
                    np.clip(canvas_f * 1.01, 0.0, 1.0),
                ], axis=-1)

                # Subtle warm candlelight flicker on the 5 exact diya flames
                diya_vis = smoothstep(T_CUT + 1.4, T_SETTLE, t) * (1.0 - smoothstep(T_ZOOM_START + 2.5, T_ZOOM_START + 7.5, t))
                if diya_vis > 0.02:
                    for dx, dy, dr, dp in DIYAS:
                        flick = 0.85 + 0.15 * math.sin(t * 9.0 + dp)
                        gx, gy = int(left + dx * draw_w), int(top + dy * draw_h)
                        rad = int(dr * draw_w * 0.55 * flick)
                        x0, y0 = max(0, gx - rad), max(0, gy - rad)
                        x1, y1 = min(W, gx + rad), min(H, gy + rad)
                        if x1 > x0 and y1 > y0:
                            yy_d, xx_d = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                            d2 = ((xx_d - gx) ** 2 + (yy_d - gy) ** 2) / max(1.0, (rad * 0.52) ** 2)
                            glow = np.exp(-d2) * 0.16 * diya_vis * flick
                            frame_f[y0:y1, x0:x1, 0] = np.clip(frame_f[y0:y1, x0:x1, 0] + glow * 1.0, 0, 1)
                            frame_f[y0:y1, x0:x1, 1] = np.clip(frame_f[y0:y1, x0:x1, 1] + glow * 0.72, 0, 1)
                            frame_f[y0:y1, x0:x1, 2] = np.clip(frame_f[y0:y1, x0:x1, 2] + glow * 0.38, 0, 1)

                # Floating golden embers rising from diyas
                e_vis = smoothstep(T_CUT + 1.6, T_SETTLE + 0.4, t)
                if e_vis > 0.02:
                    for ox, oy, rise, spd, drf, sway, ph, sz_e, loff in embers:
                        life = (t * spd * 1.4 + loff) % 1.0
                        fade = math.sin(life * math.pi) * e_vis * 0.55
                        if fade < 0.05:
                            continue
                        ex = int(left + (ox + drf * life + math.sin(t * 1.6 + ph) * sway) * draw_w)
                        ey = int(top + (oy - life * rise) * draw_h)
                        if 8 <= ex < W - 8 and 8 <= ey < H - 8:
                            cv2.circle(frame_f, (ex, ey), max(2, int(sz_e)), (fade * 1.0, fade * 0.85, fade * 0.58), -1)

                # Diamond eye & bindi glints during deep zoom
                gl_z = smoothstep(T_ZOOM_START + 2.0, T_ZOOM_START + 7.5, t)
                if gl_z > 0.02:
                    add_diamond_glint(frame_f, left + EYE_LEFT_N[0] * draw_w, top + EYE_LEFT_N[1] * draw_h, 28 + zoom * 10, gl_z * (0.5 + 0.5 * math.sin(t * 1.9 + 0.3)) ** 4 * 0.55)
                    add_diamond_glint(frame_f, left + EYE_RIGHT_N[0] * draw_w, top + EYE_RIGHT_N[1] * draw_h, 28 + zoom * 10, gl_z * (0.5 + 0.5 * math.sin(t * 1.9 + 1.5)) ** 4 * 0.55)
                    add_diamond_glint(frame_f, left + BINDI_N[0] * draw_w, top + BINDI_N[1] * draw_h, 20 + zoom * 7, gl_z * (0.5 + 0.5 * math.sin(t * 1.5 + 2.8)) ** 3.5 * 0.45)

                frame = (frame_f * 255.0).astype(np.uint8)

                chrome_op = 1.0 - smoothstep(T_ZOOM_START + 1.2, T_ZOOM_START + 5.8, t)
                if chrome_op > 0.02:
                    bh = br_chrome.shape[0]
                    a = (br_chrome[:, :, 3:4].astype(np.float32) / 255.0) * chrome_op
                    frame[:bh] = (frame[:bh].astype(np.float32) * (1 - a) + br_chrome[:, :, :3].astype(np.float32) * a).astype(np.uint8)

                if t < T_CUT + 0.16:
                    frame = (frame.astype(np.float32) * smoothstep(T_CUT, T_CUT + 0.16, t)).astype(np.uint8)

                proc.stdin.write(frame.tobytes())

            if (i + 1) % 60 == 0 or i == TOTAL_FRAMES - 1:
                print(f"  4K frame {i + 1}/{TOTAL_FRAMES}  (t={t:.2f}s)  elapsed={time.time() - t0:.1f}s", flush=True)

        proc.stdin.close()
        ret = proc.wait()
    if ret != 0:
        with open(ff_log, "r", encoding="utf-8", errors="replace") as logf:
            print("FFmpeg error:\n", logf.read(), file=sys.stderr)
        sys.exit(ret)
    if os.path.exists(ff_log):
        os.remove(ff_log)
    sz_mb = os.path.getsize(OUT_FINAL) / (1024 * 1024)
    print(f"Done! {OUT_FINAL} ({sz_mb:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
