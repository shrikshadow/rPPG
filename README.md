# rPPG Heart Rate Monitor

Real-time heart rate estimation from webcam using remote photoplethysmography (rPPG).

## How it works
- Browser captures webcam frames and sends them to the server via WebSocket
- Server detects face landmarks (MediaPipe), extracts ROI regions, and runs CHROM/POS/ICA signal processing
- BPM is estimated and sent back to the browser in real time

## ROIs used
- **Glabella** — between the eyebrows
- **Cheek 1** — right cheek
- **Cheek 2** — left cheek

---

## Run Locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```
Open http://localhost:8000

---

## Deploy to Railway (free)

1. Push this folder to a GitHub repo
2. Go to https://railway.app → New Project → Deploy from GitHub
3. Select your repo — Railway auto-detects the Procfile
4. Done! Share the public URL with anyone

## Deploy to Render (free)

1. Push to GitHub
2. Go to https://render.com → New Web Service → Connect repo
3. Set:
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Deploy → share the URL

---

## Notes
- Works on phone and PC — any device with a camera and browser
- Requires good steady lighting for accurate readings
- Keep face still for first 10–15 seconds while buffering
- If any ROI is covered the measurement resets
