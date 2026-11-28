# MATCH – mobile demo for judges (Streamlit Community Cloud)

Judges open the link on their phone → take a photo of the damaged wall →
tap the damage (red) → tap one good brick (blue) → MATCH shows the estimated
number of bricks, damaged area, material ranking and a rendered repair.

## What is different from the desktop workbench
- **Tap-to-segment SAM** (point prompts) instead of "segment everything":
  one image read (~5–15 s on cloud CPU), then every tap is instant.
- **Low-memory attention patch**: same SAM results, peak RAM ~1.3 GB instead of ~3.5 GB
  (Community Cloud limit is ~2.7 GB).
- **No D:\ paths**: materials CSV + textures are bundled in `assets/materials/`.
- **SAM weights download automatically** on first start (official Meta URL),
  so the 375 MB file is NOT in GitHub.
- Photos are resized to 1024 px; one SAM run at a time (queue) so several
  judges cannot crash the server together.

## Deploy
1. Create a new GitHub repo (e.g. `match-demo`) and upload everything in this folder
   (`app.py`, `match_core.py`, `requirements.txt`, `.streamlit/`, `assets/`, `weights/.gitkeep`, `.gitignore`).
2. Go to share.streamlit.io → **Create app** → pick the repo, branch `main`,
   main file `app.py`.
3. **Advanced settings → Python 3.12**. Deploy. First build takes ~5–10 min (torch).
4. Optional: in app settings, set a custom subdomain, e.g. `match-nriis.streamlit.app`,
   and make a QR code of that link for the poster/booth.

## Optional demo photo
Put a real wall photo at `assets/demo_wall.jpg` → a "Use demo wall" button appears.

## On presentation day
- Open the link yourself 15–30 min before: free apps sleep after inactivity
  and the first start downloads the SAM weights (~1 min).
- Phones need the HTTPS link (streamlit.app is HTTPS) to use the camera.
- Keep the laptop version (`start.bat`, GPU) ready as backup.
