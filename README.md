# apoorvakhatri-digit-portrait

A Full HD (`1080×1920`, `30 fps`) digit-mosaic portrait video and interactive web experience featuring **`akhatri.jpg`**.

## What's Inside

- **`index.html`** — Interactive HTML5 Canvas **"Smile — Digits"** experience. Opens directly in a browser (and works on GitHub Pages) with a swirling right-to-left digit reveal, subtle ambient sparks, smooth zoom into the eyes, replay/pause controls, and optional audio playback.
- **`akhatri.jpg`** — Source portrait photo used for both the live web app and rendered video.
- **`apoorvakhatri-digit-portrait-fullhd.mp4`** — Full HD (`1080×1920`, H.264, `30 fps`, AAC stereo audio) rendered video (available under [Releases → v1.0.0](https://github.com/dilipsook/apoorvakhatri-digit-portrait/releases/tag/v1.0.0)) matching the reference timeline:
  1. `0.00s – 2.05s` — Dark-mode VS Code scrolling code intro
  2. `2.05s – 4.90s` — Swirling digit swarm converging right-to-left into the portrait
  3. `4.90s – 7.95s` — Crisp monochrome digit-mosaic portrait hold
  4. `7.95s – 20.20s` — Smooth cinematic zoom into her eyes with floating digit glints
- **Live Interactive Preview** — [dilipsook.github.io/apoorvakhatri-digit-portrait](https://dilipsook.github.io/apoorvakhatri-digit-portrait/)
- **`render_video.py`** — Reproducible Python + NumPy + OpenCV + Pillow + FFmpeg Full HD video renderer.

## Run Locally

Serve the folder locally so the browser loads the image and audio cleanly:

```bash
python -m http.server 8080
```

Then open `http://localhost:8080/index.html`.

## Re-render the Full HD Video

```bash
pip install numpy opencv-python pillow
python render_video.py
```

Preview key frames only:

```bash
python render_video.py --preview
```
