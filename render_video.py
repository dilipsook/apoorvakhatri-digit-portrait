"""
Full HD (1080x1920, 30 fps) digit-mosaic portrait video renderer.
Recreates the reference video style using akhatri.jpg and audio.m4a:
  - 0.00s - 2.05s : Dark VS Code scrolling code intro
  - 2.05s - 4.90s : Swirling digit swarm converging right-to-left into portrait
  - 4.90s - 7.95s : Crisp full digit-mosaic portrait hold with gentle shimmer
  - 7.95s - 20.20s: Smooth cinematic zoom into her eyes (with floating digit glints)
"""
import argparse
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
OUT_VIDEO = os.path.join(SCRIPT_DIR, "apoorvakhatri-digit-portrait-fullhd.mp4")

W, H = 1080, 1920
FPS = 30
DURATION = 20.20
TOTAL_FRAMES = int(round(DURATION * FPS))  # 606

# Timeline (matched to reference video)
T_CUT = 2.05
T_SETTLE = 4.90
T_ZOOM_START = 7.95

# Photo crop & eye midpoint (in cropped 1206x1515 normalized coords)
CROP_TOP = 26
EYE_LEFT_PX = (540, 376)
EYE_RIGHT_PX = (670, 371)

FONT_BOLD = r"C:\Windows\Fonts\consolab.ttf"
FONT_REG = r"C:\Windows\Fonts\consola.ttf"
FONT_UI = r"C:\Windows\Fonts\segoeui.ttf"

# Digit grid (280 cols, supersampled to 4480px wide so zoom >4x stays 1:1 razor-sharp!)
COLS = 280
CELL_PX = 16  # Master canvas width = 4480 px!


def smoothstep(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def ease_in_out_cubic(x):
    t = max(0.0, min(1.0, x))
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def ease_out_quart(x):
    t = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - t) ** 4


def load_and_enhance_photo(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im = im.crop((0, CROP_TOP, im.width, im.height))
    src_w, src_h = im.size
    arr = np.array(im, dtype=np.float32) / 255.0

    # Eye midpoint in normalized cropped coords
    eye_mx = 0.5 * (EYE_LEFT_PX[0] + EYE_RIGHT_PX[0]) / src_w
    eye_my = 0.5 * (EYE_LEFT_PX[1] + EYE_RIGHT_PX[1]) / src_h

    # Warm-skin luminance weighting
    lum = 0.48 * arr[:, :, 0] + 0.42 * arr[:, :, 1] + 0.10 * arr[:, :, 2]

    # Balanced portrait fill-light lifting the candlelit viewer-left eye & cheek naturally
    yy, xx = np.mgrid[0:src_h, 0:src_w].astype(np.float32)
    nx = xx / src_w
    ny = yy / src_h
    fill_face_left = np.exp(-(((nx - 0.44) / 0.14) ** 2 + ((ny - 0.255) / 0.12) ** 2))
    fill_eye_left = np.exp(-(((nx - 0.455) / 0.055) ** 2 + ((ny - 0.248) / 0.042) ** 2))
    lum = np.clip(lum * (1.0 + 0.85 * fill_face_left + 0.55 * fill_eye_left), 0.0, 1.0)

    # CLAHE local contrast blended with original luminance
    lum8 = np.clip(lum * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.3, tileGridSize=(8, 8))
    lum_c = clahe.apply(lum8).astype(np.float32) / 255.0
    blend = 0.48 * lum + 0.52 * lum_c

    # Soft studio-black portrait vignette (no harsh box edges — pure velvet fade!)
    d_face = ((nx - 0.52) / 0.36) ** 2 + ((ny - 0.26) / 0.30) ** 2
    d_body = ((nx - 0.52) / 0.46) ** 2 + ((ny - 0.58) / 0.30) ** 2
    d_thali = ((nx - 0.58) / 0.42) ** 2 + ((ny - 0.80) / 0.19) ** 2
    mask = np.clip(
        np.exp(-d_face * 0.68) * 1.25
        + np.exp(-d_body * 0.82) * 0.78
        + np.exp(-d_thali * 0.78) * 0.92,
        0.0,
        1.0,
    )
    # Feather outer rectangle borders smoothly into pure OLED black
    edge_x = np.clip(np.minimum(nx, 1.0 - nx) / 0.08, 0.0, 1.0)
    edge_y = np.clip(np.minimum(ny, 1.0 - ny) / 0.08, 0.0, 1.0)
    mask *= (edge_x * edge_y) ** 0.75

    # Lift shadows warmly & crush murky curtain background to deep velvet OLED black
    lifted = np.power(np.clip(blend, 0.0, 1.0), 0.56)
    lifted = np.clip((lifted - 0.19) / 0.81, 0.0, 1.0) * mask

    # Unsharp mask for crisp eyelashes, bindi, eyebrows, curly hair, and embroidery
    blur = cv2.GaussianBlur(lifted, (0, 0), 2.2)
    sharp = np.clip(lifted + 0.85 * (lifted - blur), 0.0, 1.0)

    # Normalize highlights cleanly and give slight studio midtone richness
    p992 = float(np.percentile(sharp, 99.2))
    sharp = np.clip(sharp / max(p992, 0.40), 0.0, 1.0)
    sharp = np.power(sharp, 0.82)

    return sharp, src_w / src_h, (eye_mx, eye_my)


def build_digit_sprites(cell_px=CELL_PX):
    """Pre-render dense, crisp anti-aliased white digit glyphs (0-9) at multiple scales."""
    sprites = {}
    font_cache = {}
    for ch in "0123456789":
        sprites[ch] = []
        for s_idx in range(6):
            # Tighter, bolder glyph fills cell generously like the reference halftone digits!
            scale = 0.76 + s_idx * 0.105  # 0.76x .. 1.285x of cell_px
            px_size = max(6, int(round(cell_px * scale)))
            if px_size not in font_cache:
                font_cache[px_size] = ImageFont.truetype(FONT_BOLD, px_size)
            tile = Image.new("L", (cell_px, cell_px), 0)
            draw = ImageDraw.Draw(tile)
            draw.text((cell_px / 2, cell_px / 2), ch, fill=255, font=font_cache[px_size], anchor="mm")
            sprites[ch].append(np.array(tile, dtype=np.float32) / 255.0)
    return sprites


def build_master_and_particles(gray, aspect):
    rows = int(round(COLS / aspect))
    small = cv2.resize(gray, (COLS, rows), interpolation=cv2.INTER_AREA)

    sprites = build_digit_sprites(CELL_PX)
    master = np.zeros((rows * CELL_PX, COLS * CELL_PX), dtype=np.float32)

    rng = np.random.default_rng(20270101)
    # Mix digits naturally, favoring fuller digits in bright highlights
    palette = list("1742356908")

    p_nx, p_ny, p_v, p_ch = [], [], [], []
    p_start, p_arrive, p_sx, p_sy, p_amp, p_freq, p_phase = [], [], [], [], [], [], []

    # Sample subset for swirling flying particles so animation is fast & lush (not cluttered)
    for r in range(rows):
        ny = (r + 0.5) / rows
        y0 = r * CELL_PX
        for c in range(COLS):
            v = float(small[r, c])
            if v < 0.04:
                continue
            nx = (c + 0.5) / COLS
            x0 = c * CELL_PX

            d_pos = int(np.clip(round(v * 7.8 + rng.normal(0, 1.5)), 0, 9))
            ch = palette[d_pos]
            s_idx = int(np.clip(round(v * 5.0), 0, 5))
            bright = float(np.clip(math.pow(v, 0.72) * 1.18, 0.0, 1.0))

            # Stamp bold digit glyph into supersampled master mosaic
            master[y0:y0 + CELL_PX, x0:x0 + CELL_PX] = np.maximum(
                master[y0:y0 + CELL_PX, x0:x0 + CELL_PX],
                sprites[ch][s_idx] * bright,
            )

            # Every 2nd cell joins the individual swirling particle blizzard (~26k crisp flying digits!)
            if (r + c) % 2 == 0 and v > 0.065:
                wave = (1.0 - nx) * 0.68 + rng.normal(0, 0.08) + 0.045 * math.sin(ny * 7.5)
                wave = float(np.clip(wave, 0.0, 1.0))
                arrive = T_CUT + 0.85 + wave * (T_SETTLE - T_CUT - 0.85)
                travel = float(rng.uniform(0.85, 1.45))

                p_nx.append(nx)
                p_ny.append(ny)
                p_v.append(bright)
                p_ch.append(int(ch))
                p_start.append(max(T_CUT, arrive - travel))
                p_arrive.append(arrive)
                p_sx.append(float(rng.uniform(-0.95, -0.05)))
                p_sy.append(float(ny + rng.normal(0, 0.22)))
                p_amp.append(float(rng.uniform(0.025, 0.095)))
                p_freq.append(float(rng.uniform(2.5, 5.2)))
                p_phase.append(float(rng.uniform(0, math.tau)))

    # Blend subtle continuous photographic tone *strictly* behind digits so midtones stay
    # rich and luminous just like the reference portrait while every digit stays razor-sharp!
    tone_up = np.clip(cv2.resize(small, (COLS * CELL_PX, rows * CELL_PX), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
    master = np.clip(master * 0.96 + (tone_up ** 0.90) * 0.24, 0.0, 1.0)

    particles = {
        "nx": np.array(p_nx, dtype=np.float32),
        "ny": np.array(p_ny, dtype=np.float32),
        "v": np.array(p_v, dtype=np.float32),
        "ch": np.array(p_ch, dtype=np.int32),
        "start": np.array(p_start, dtype=np.float32),
        "arrive": np.array(p_arrive, dtype=np.float32),
        "sx": np.array(p_sx, dtype=np.float32),
        "sy": np.array(p_sy, dtype=np.float32),
        "amp": np.array(p_amp, dtype=np.float32),
        "freq": np.array(p_freq, dtype=np.float32),
        "phase": np.array(p_phase, dtype=np.float32),
    }

    # Tiny pre-rendered 9x9 glowing glyph stamps for fast vectorized swarm stamping
    swarm_glyphs = []
    font_s = ImageFont.truetype(FONT_BOLD, 9)
    for d in range(10):
        tile = Image.new("L", (9, 9), 0)
        ImageDraw.Draw(tile).text((4.5, 4.5), str(d), fill=255, font=font_s, anchor="mm")
        swarm_glyphs.append(np.array(tile, dtype=np.float32) / 255.0)

    # Just a few ultra-subtle ambient glints (never blocking her face/eyes!)
    sparks = [
        {"nx": 0.494, "ny": 0.285, "ch": "8", "vx": 0.0, "vy": -0.0008, "phase": 1.2, "size": 0.95},
        {"nx": 0.14, "ny": 0.22, "ch": "0", "vx": 0.002, "vy": -0.004, "phase": 0.4, "size": 0.85},
        {"nx": 0.86, "ny": 0.30, "ch": "4", "vx": -0.001, "vy": -0.003, "phase": 2.1, "size": 0.80},
        {"nx": 0.18, "ny": 0.68, "ch": "7", "vx": 0.001, "vy": -0.004, "phase": 3.5, "size": 0.85},
        {"nx": 0.82, "ny": 0.72, "ch": "2", "vx": -0.002, "vy": -0.005, "phase": 4.8, "size": 0.80},
    ]

    master_u8 = np.clip(master * 255.0, 0, 255).astype(np.uint8)
    print(f"Built master mosaic {master_u8.shape[1]}x{master_u8.shape[0]} with {len(p_nx)} swarm particles.")
    return master_u8, particles, swarm_glyphs, sparks


def build_vscode_intro_canvas():
    """Create a tall crisp dark-mode VS Code editor texture to scroll smoothly during 0.00s - 2.05s."""
    code_lines = [
        [("<!doctype html>", "#808080")],
        [("<html ", "#569cd6"), ('lang="en"', "#ce9178"), (">", "#808080")],
        [("<head>", "#569cd6")],
        [("  <meta ", "#569cd6"), ('charset="utf-8"', "#ce9178"), (" />", "#808080")],
        [("  <title>", "#569cd6"), ("Smile — Digits", "#d4d4d4"), ("</title>", "#569cd6")],
        [("</head>", "#569cd6")],
        [("<body>", "#569cd6")],
        [("  <canvas ", "#569cd6"), ('id="c"', "#ce9178"), ("></canvas>", "#808080")],
        [("  <script ", "#569cd6"), ('type="module"', "#ce9178"), (">", "#808080")],
        [("  const ", "#569cd6"), ("PHOTO ", "#4fc1ff"), ("= ", "#d4d4d4"), ("'akhatri.jpg'", "#ce9178"), (";", "#d4d4d4")],
        [("  const ", "#569cd6"), ("COLS  ", "#4fc1ff"), ("= ", "#d4d4d4"), ("204", "#b5cea8"), (";   ", "#d4d4d4"), ("// digit columns across portrait", "#6a9955")],
        [("  const ", "#569cd6"), ("EYE_X ", "#4fc1ff"), ("= ", "#d4d4d4"), ("0.507", "#b5cea8"), ("; ", "#d4d4d4"), ("// target eye midpoint x", "#6a9955")],
        [("  const ", "#569cd6"), ("EYE_Y ", "#4fc1ff"), ("= ", "#d4d4d4"), ("0.246", "#b5cea8"), ("; ", "#d4d4d4"), ("// target eye midpoint y", "#6a9955")],
        [("  function ", "#569cd6"), ("rnd", "#dcdcaa"), ("() {", "#d4d4d4")],
        [("    let ", "#569cd6"), ("t = Math.imul(a ^ (a >>> ", "#d4d4d4"), ("15", "#b5cea8"), ("), ", "#d4d4d4"), ("1", "#b5cea8"), (" | a);", "#d4d4d4")],
        [("    return ", "#c586c0"), ("((t ^ (t >>> ", "#d4d4d4"), ("14", "#b5cea8"), (")) >>> ", "#d4d4d4"), ("0", "#b5cea8"), (") / ", "#d4d4d4"), ("4294967296", "#b5cea8"), (";", "#d4d4d4")],
        [("  }", "#d4d4d4")],
        [("", "#d4d4d4")],
        [("  // luminance-weighted halftone digit matrix", "#6a9955")],
        [("  const ", "#569cd6"), ("DIGITS ", "#4fc1ff"), ("= ", "#d4d4d4"), ("'1742356908'", "#ce9178"), (";", "#d4d4d4")],
        [("  const ", "#569cd6"), ("MAP ", "#4fc1ff"), ("= [", "#d4d4d4")],
    ]
    # Add colorful repeating encoded particle rows just like the reference VS Code scroll!
    rng = np.random.default_rng(42)
    colors = ["#b5cea8", "#ce9178", "#4fc1ff", "#dcdcaa", "#c586c0", "#569cd6", "#d4d4d4"]
    for i in range(62):
        segs = [("    ", "#d4d4d4")]
        if i % 9 == 4:
            segs.append(("// the window reflection & eye catchlight", "#6a9955"))
        elif i % 11 == 7:
            segs.append(("// photo pixels per face unit", "#6a9955"))
        else:
            for _ in range(9):
                val = "".join(str(x) for x in rng.integers(0, 10, size=6))
                segs.append((val + " ", colors[int(rng.integers(0, len(colors)))]))
        code_lines.append(segs)
    code_lines += [
        [("  ];", "#d4d4d4")],
        [("  function ", "#569cd6"), ("buildSwarm", "#dcdcaa"), ("(lum, cols, rows) {", "#d4d4d4")],
        [("    const ", "#569cd6"), ("out = [];", "#d4d4d4")],
        [("    for ", "#c586c0"), ("(let y = 0; y < rows; y++) {", "#d4d4d4")],
        [("      for ", "#c586c0"), ("(let x = 0; x < cols; x++) {", "#d4d4d4")],
        [("        const ", "#569cd6"), ("v = lum[y * cols + x];", "#d4d4d4")],
        [("        if ", "#c586c0"), ("(v < ", "#d4d4d4"), ("0.045", "#b5cea8"), (") ", "#d4d4d4"), ("continue", "#c586c0"), (";", "#d4d4d4")],
        [("        const ", "#569cd6"), ("wave = (1 - x / cols) * ", "#d4d4d4"), ("0.70", "#b5cea8"), (" + rnd() * ", "#d4d4d4"), ("0.18", "#b5cea8"), (";", "#d4d4d4")],
        [("        out.push({ x, y, v, wave, phase: rnd() * ", "#d4d4d4"), ("6.283", "#b5cea8"), (" });", "#d4d4d4")],
        [("      }", "#d4d4d4")],
        [("    }", "#d4d4d4")],
        [("    return ", "#c586c0"), ("out;", "#d4d4d4")],
        [("  }", "#d4d4d4")],
        [("  function ", "#569cd6"), ("zoomToEyes", "#dcdcaa"), ("(t) {", "#d4d4d4")],
        [("    const ", "#569cd6"), ("p = smoothstep(", "#d4d4d4"), ("7.95", "#b5cea8"), (", ", "#d4d4d4"), ("20.20", "#b5cea8"), (", t);", "#d4d4d4")],
        [("    return ", "#c586c0"), ("1.0 + ", "#d4d4d4"), ("3.55", "#b5cea8"), (" * Math.pow(p, ", "#d4d4d4"), ("1.38", "#b5cea8"), (");", "#d4d4d4")],
        [("  }", "#d4d4d4")],
        [("  requestAnimationFrame(draw);", "#dcdcaa")],
        [("  </script>", "#569cd6")],
        [("</body>", "#569cd6")],
        [("</html>", "#808080")],
    ]

    line_h = 34
    scroll_h = max(H * 2, len(code_lines) * line_h + 400)
    code_img = Image.new("RGB", (W - 76, scroll_h), (24, 24, 26))
    draw = ImageDraw.Draw(code_img)
    f_code = ImageFont.truetype(FONT_REG, 22)
    f_ln = ImageFont.truetype(FONT_REG, 19)

    for idx, segs in enumerate(code_lines):
        y = 30 + idx * line_h
        draw.text((14, y + 2), f"{idx + 1:3d}", fill=(100, 100, 108), font=f_ln)
        x = 74
        for txt, col in segs:
            draw.text((x, y), txt, fill=col, font=f_code)
            x += draw.textlength(txt, font=f_code)

    return np.array(code_img, dtype=np.uint8)


def build_chrome_overlays():
    """Build sleek static UI chrome overlays for VS Code and Browser views."""
    # VS Code chrome (top bar + left activity bar)
    vs = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(vs)
    f_ui = ImageFont.truetype(FONT_UI, 21)
    f_sm = ImageFont.truetype(FONT_UI, 17)

    # Top titlebar
    d.rectangle([0, 0, W, 64], fill=(30, 30, 32, 255))
    d.ellipse([24, 22, 42, 40], fill=(255, 95, 86, 255))
    d.ellipse([54, 22, 72, 40], fill=(255, 189, 46, 255))
    d.ellipse([84, 22, 102, 40], fill=(39, 201, 63, 255))
    d.text((W // 2, 32), "apoorvakhatri-digits — index.html", fill=(180, 180, 186, 255), font=f_ui, anchor="mm")

    # Tab bar
    d.rectangle([0, 64, W, 118], fill=(37, 37, 40, 255))
    d.rectangle([76, 64, 300, 118], fill=(24, 24, 26, 255))
    d.rectangle([76, 64, 300, 67], fill=(0, 122, 204, 255))
    d.text((112, 91), "index.html", fill=(235, 235, 240, 255), font=f_ui, anchor="lm")
    d.text((274, 91), "×", fill=(160, 160, 165, 255), font=f_ui, anchor="mm")

    # Breadcrumb
    d.rectangle([76, 118, W, 156], fill=(24, 24, 26, 255))
    d.text((98, 137), "apoorvakhatri-digits  >  index.html  >  <script type=\"module\">", fill=(140, 140, 148, 255), font=f_sm, anchor="lm")
    d.line([(0, 156), (W, 156)], fill=(45, 45, 48, 255), width=1)

    # Left activity bar
    d.rectangle([0, 64, 76, H], fill=(32, 32, 35, 255))
    d.line([(76, 64), (76, H)], fill=(45, 45, 48, 255), width=1)
    # Minimal icon glyphs
    for i, cy in enumerate([120, 195, 270, 345]):
        col = (230, 230, 235, 255) if i == 0 else (120, 120, 128, 255)
        if i == 0:
            d.rectangle([0, cy - 30, 4, cy + 30], fill=(230, 230, 235, 255))
        d.rectangle([24, cy - 15, 52, cy + 15], outline=col, width=2)
        if i == 0:
            d.line([(30, cy - 5), (46, cy - 5)], fill=col, width=2)
            d.line([(30, cy + 4), (42, cy + 4)], fill=col, width=2)
    vs_np = np.array(vs, dtype=np.uint8)

    # Browser chrome (top sleek dark tab & URL bar)
    br = Image.new("RGBA", (W, 112), (0, 0, 0, 0))
    bd = ImageDraw.Draw(br)
    bd.rectangle([0, 0, W, 56], fill=(24, 24, 26, 255))
    bd.ellipse([22, 19, 38, 35], fill=(255, 95, 86, 255))
    bd.ellipse([48, 19, 64, 35], fill=(255, 189, 46, 255))
    bd.ellipse([74, 19, 90, 35], fill=(39, 201, 63, 255))
    bd.rounded_rectangle([114, 10, 400, 56], radius=12, fill=(40, 40, 44, 255))
    bd.text((146, 33), "Smile — Digits", fill=(232, 232, 236, 255), font=f_sm, anchor="lm")
    bd.text((378, 33), "×", fill=(150, 150, 158, 255), font=f_sm, anchor="mm")
    bd.rectangle([0, 56, W, 112], fill=(40, 40, 44, 255))
    bd.rounded_rectangle([24, 66, W - 24, 102], radius=18, fill=(24, 24, 27, 255))
    bd.text((52, 84), "http://localhost:8080/apoorvakhatri-digits/index.html", fill=(195, 195, 204, 255), font=f_sm, anchor="lm")
    br_np = np.array(br, dtype=np.uint8)

    return vs_np, br_np


def render_frame(t, aspect, eye_mid, master_u8, particles, swarm_glyphs, sparks, code_np, vs_chrome, br_chrome, spark_font_cache):
    # --- PHASE 1: VS Code Scrolling Intro (0.00s - 2.05s) ---
    if t < T_CUT:
        frame = np.full((H, W, 3), 24, dtype=np.uint8)
        prog = t / T_CUT
        max_scroll = max(0, code_np.shape[0] - (H - 156))
        # Fast smooth scroll down through the code then slight ease at end
        scroll_y = int(round(ease_in_out_cubic(prog) * min(max_scroll, 1950)))
        vis_h = H - 156
        crop = code_np[scroll_y:scroll_y + vis_h, :, :]
        # Subtle vertical motion blur during rapid scroll speed
        if 0.15 < prog < 0.85:
            k = np.zeros((5, 1), dtype=np.float32)
            k[:, 0] = 1.0 / 5.0
            crop = cv2.filter2D(crop, -1, k)
        frame[156:156 + crop.shape[0], 76:76 + crop.shape[1]] = crop

        # Composite VS Code chrome
        alpha = vs_chrome[:, :, 3:4].astype(np.float32) / 255.0
        frame = (frame.astype(np.float32) * (1 - alpha) + vs_chrome[:, :, :3].astype(np.float32) * alpha).astype(np.uint8)

        # Tiny flash/fade out right on cut frame
        if t > T_CUT - 0.10:
            fade = (T_CUT - t) / 0.10
            frame = (frame.astype(np.float32) * max(0.0, fade)).astype(np.uint8)
        return frame

    # --- PHASE 2, 3, 4: Browser Digit-Mosaic Experience (2.05s - 20.20s) ---
    canvas_f = np.zeros((H, W), dtype=np.float32)

    # Portrait base rectangle centered in 1080x1920 below subtle browser bar
    base_w = 1028.0
    base_h = base_w / aspect
    if base_h > 1420.0:
        base_h = 1420.0
        base_w = base_h * aspect

    z_p = smoothstep(T_ZOOM_START, DURATION, t)
    zoom = 1.0 + 2.90 * (z_p ** 1.30)

    cx = W * 0.5
    cy = H * 0.520
    focus_x = 0.5 + (eye_mid[0] - 0.5) * ease_in_out_cubic(z_p)
    focus_y = 0.5 + (eye_mid[1] - 0.5) * ease_in_out_cubic(z_p)

    draw_w = base_w * zoom
    draw_h = base_h * zoom
    left = cx - focus_x * draw_w
    top = cy - focus_y * draw_h

    # Warp supersampled master mosaic straight to screen (ALWAYS >1:1 sharp!)
    mh, mw = master_u8.shape
    sx = draw_w / mw
    sy = draw_h / mh
    M = np.array([[sx, 0.0, left], [0.0, sy, top]], dtype=np.float32)
    interp = cv2.INTER_AREA if sx < 1.0 else cv2.INTER_CUBIC
    warped = cv2.warpAffine(master_u8, M, (W, H), flags=interp, borderValue=0).astype(np.float32) / 255.0

    # Right-to-left reveal mask during swarm convergence
    if t < T_SETTLE + 0.15:
        settle_p = (t - (T_CUT + 0.80)) / (T_SETTLE - T_CUT - 0.80)
        xx = (np.arange(W, dtype=np.float32) - left) / max(draw_w, 1.0)
        reveal_edge = 1.15 - settle_p * 1.25
        # Soft feathered reveal from right to left
        mask_w = np.clip((xx - reveal_edge) / 0.16, 0.0, 1.0)
        # Ensure pure full settled after T_SETTLE
        if t > T_SETTLE - 0.25:
            blend_full = smoothstep(T_SETTLE - 0.25, T_SETTLE + 0.15, t)
            mask_w = mask_w * (1 - blend_full) + blend_full
        canvas_f = warped * mask_w[None, :]

        # Stamp swirling digit particles flying in from left
        st = particles["start"]
        ar = particles["arrive"]
        active = (t >= st) & (t < ar + 0.06)
        if np.any(active):
            idx = np.nonzero(active)[0]
            u = np.clip((t - st[idx]) / np.maximum(ar[idx] - st[idx], 1e-4), 0.0, 1.0)
            e = 1.0 - (1.0 - u) ** 4
            swirl = (1.0 - e) * particles["amp"][idx] * np.sin(u * particles["freq"][idx] * math.pi + particles["phase"][idx])
            px = particles["sx"][idx] + (particles["nx"][idx] - particles["sx"][idx]) * e
            py = particles["sy"][idx] + (particles["ny"][idx] - particles["sy"][idx]) * e + swirl
            scr_x = np.round(left + px * draw_w).astype(np.int32)
            scr_y = np.round(top + py * draw_h).astype(np.int32)
            val = particles["v"][idx] * (0.45 + 0.68 * np.clip(u * 4.0, 0.0, 1.0)) * (1.0 - np.clip((t - ar[idx]) / 0.06, 0.0, 1.0))
            chs = particles["ch"][idx]

            inb = (scr_x >= 5) & (scr_x < W - 5) & (scr_y >= 5) & (scr_y < H - 5)
            scr_x, scr_y, val, chs, e = scr_x[inb], scr_y[inb], val[inb], chs[inb], e[inb]

            # Add luminous motion-streak points for fast-moving particles
            dx_trail = ((1.0 - e) * -14.0).astype(np.int32)
            for j in range(len(scr_x)):
                cxp, cyp = int(scr_x[j]), int(scr_y[j])
                v = float(val[j])
                g = swarm_glyphs[int(chs[j])]
                patch = canvas_f[cyp - 4:cyp + 5, cxp - 4:cxp + 5]
                np.maximum(patch, g * v, out=patch)
                tx = cxp + int(dx_trail[j])
                if 5 <= tx < W - 5 and e[j] < 0.78:
                    canvas_f[cyp, tx] = max(canvas_f[cyp, tx], v * 0.45)
    else:
        canvas_f = warped

    # Subtle living breathing luminance pulse
    breath = 1.0 + 0.028 * math.sin((t - T_SETTLE) * 1.6)
    canvas_f = np.clip(canvas_f * breath, 0.0, 1.0)

    # OLED soft additive bloom so bright digits glow radiantly on pure black
    bloom = cv2.GaussianBlur(canvas_f, (0, 0), 12.0)
    canvas_f = np.clip(canvas_f + 0.30 * bloom, 0.0, 1.0)

    # Ambient floating silver digit sparks (subtle depth + nose-bridge '8' glint!)
    spark_fade = smoothstep(T_CUT + 1.8, T_SETTLE + 0.8, t)
    if spark_fade > 0.02:
        pil_ov = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(pil_ov)
        for s in sparks:
            nx_s = (s["nx"] + math.sin(t * 0.42 + s["phase"]) * 0.012 + t * s["vx"]) % 1.0
            ny_s = (s["ny"] + t * s["vy"]) % 1.0
            sx_p = left + nx_s * draw_w
            sy_p = top + ny_s * draw_h
            if -24 <= sx_p <= W + 24 and -24 <= sy_p <= H + 24:
                tw = (0.5 + 0.5 * math.sin(t * 2.1 + s["phase"])) ** 2.6
                a = int(round(135 * spark_fade * tw))
                if a > 20:
                    fpx = int(round((10 + zoom * 2.6) * s["size"]))
                    if fpx not in spark_font_cache:
                        spark_font_cache[fpx] = ImageFont.truetype(FONT_BOLD, fpx)
                    d.text((sx_p, sy_p), s["ch"], fill=a, font=spark_font_cache[fpx], anchor="mm")
        ov_np = np.array(pil_ov, dtype=np.float32) / 255.0
        canvas_f = np.clip(canvas_f + ov_np, 0.0, 1.0)

    # Convert monochrome to crisp slightly cool-silver RGB
    u8 = (canvas_f * 255.0).astype(np.float32)
    frame = np.stack([
        np.clip(u8 * 0.99, 0, 255),  # R
        np.clip(u8 * 0.995, 0, 255), # G
        np.clip(u8 * 1.01, 0, 255),  # B (subtle crisp OLED white)
    ], axis=-1).astype(np.uint8)

    # Sleek dark browser chrome bar at top (fades cleanly away as zoom fills the frame)
    chrome_opacity = 1.0 - smoothstep(T_ZOOM_START + 1.5, T_ZOOM_START + 6.5, t)
    if chrome_opacity > 0.02:
        bh = br_chrome.shape[0]
        a = (br_chrome[:, :, 3:4].astype(np.float32) / 255.0) * chrome_opacity
        frame[:bh, :, :] = (
            frame[:bh, :, :].astype(np.float32) * (1 - a)
            + br_chrome[:, :, :3].astype(np.float32) * a
        ).astype(np.uint8)

    # Fade in smoothly right at T_CUT
    if t < T_CUT + 0.14:
        fi = smoothstep(T_CUT, T_CUT + 0.14, t)
        frame = (frame.astype(np.float32) * fi).astype(np.uint8)

    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true", help="Render key preview PNGs only")
    ap.add_argument("--out", default=OUT_VIDEO, help="Output MP4 path")
    args = ap.parse_args()

    t0 = time.time()
    print("Loading & enhancing akhatri.jpg ...")
    gray, aspect, eye_mid = load_and_enhance_photo(PHOTO_PATH)
    master_u8, particles, swarm_glyphs, sparks = build_master_and_particles(gray, aspect)
    code_np = build_vscode_intro_canvas()
    vs_chrome, br_chrome = build_chrome_overlays()
    spark_font_cache = {}

    if args.preview:
        prev_dir = os.path.join(SCRIPT_DIR, "_preview")
        os.makedirs(prev_dir, exist_ok=True)
        for ts in [0.9, 3.3, 4.1, 6.2, 13.5, 19.2]:
            fr = render_frame(ts, aspect, eye_mid, master_u8, particles, swarm_glyphs, sparks, code_np, vs_chrome, br_chrome, spark_font_cache)
            out_p = os.path.join(prev_dir, f"preview_{ts:04.1f}s.png")
            cv2.imwrite(out_p, cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
            print(f"Saved {out_p}")
        return

    cmd = [
        "ffmpeg", "-y", "-loglevel", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-i", AUDIO_PATH,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.2",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        "-movflags", "+faststart",
        args.out,
    ]
    print(f"Rendering {TOTAL_FRAMES} Full HD frames ({W}x{H} @ {FPS}fps) -> {args.out}", flush=True)
    ff_log = os.path.join(SCRIPT_DIR, "_ffmpeg.log")
    with open(ff_log, "wb") as logf:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=logf)
        for i in range(TOTAL_FRAMES):
            t = i / FPS
            fr = render_frame(t, aspect, eye_mid, master_u8, particles, swarm_glyphs, sparks, code_np, vs_chrome, br_chrome, spark_font_cache)
            proc.stdin.write(fr.tobytes())
            if (i + 1) % 60 == 0 or i == TOTAL_FRAMES - 1:
                elapsed = time.time() - t0
                print(f"  frame {i + 1}/{TOTAL_FRAMES}  (t={t:.2f}s)  elapsed={elapsed:.1f}s", flush=True)
        proc.stdin.close()
        ret = proc.wait()
    if ret != 0:
        with open(ff_log, "r", encoding="utf-8", errors="replace") as logf:
            print("FFmpeg error:\n", logf.read(), file=sys.stderr)
        sys.exit(ret)
    if os.path.exists(ff_log):
        os.remove(ff_log)
    sz_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"Done! {args.out} ({sz_mb:.2f} MB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
