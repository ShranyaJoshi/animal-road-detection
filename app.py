"""
app.py - Flask web interface for Animal Road Detection.

FEATURES:
    ✅ Pause / Resume button on the web page
    ✅ Ctrl+C in terminal cleanly stops the server AND releases the camera
    ✅ Stop button in browser (same as Ctrl+C)
    ✅ Speed optimizations:
         - INFER_SIZE = 320  (2× faster than 640, slight accuracy trade-off)
         - SKIP_FRAMES = 1   (run YOLO every 2nd frame, draw boxes on all)
         - Model warm-up pass at startup so first frame is instant

USAGE:
    python app.py
    Then open: http://127.0.0.1:5000

ROUTES:
    /        Home dashboard
    /video   Live MJPEG detection stream
    /status  JSON: current detection status
    /pause   POST: toggle pause / resume
    /stop    POST: stop server gracefully (same as Ctrl+C)
"""

import cv2
import time
import signal
import threading
import numpy as np
from flask import Flask, Response, render_template_string, jsonify
from ultralytics import YOLO

app = Flask(__name__)

# ==============================================================
#  WEBCAM INDEX — change if Iriun camera does not open
# ==============================================================
WEBCAM_INDEX = 0          # Try 1 for Iriun phone camera
# ==============================================================

# ==============================================================
#  MODEL PATH — path to trained weights
# ==============================================================
MODEL_PATH = "yolov8n.pt"
# For testing before training:  MODEL_PATH = "yolov8n.pt"
# ==============================================================

# ── Speed settings ────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.40   # lower = more detections but slower
INFER_SIZE           = 320    # 320 is ~2x faster than 640 on CPU
SKIP_FRAMES          = 1      # run YOLO every N+1 frames (1 = every 2nd frame)
JPEG_QUALITY         = 75     # JPEG stream quality (60–80 is fine)
# ─────────────────────────────────────────────────────────────

# ── Shared state ──────────────────────────────────────────────
latest_status = {
    "animal_detected": False,
    "detections": [],
    "fps": 0.0,
    "paused": False,
}
state_lock   = threading.Lock()
paused_event = threading.Event()   # clear = paused, set = running
stop_event   = threading.Event()   # set = shut everything down

paused_event.set()   # start in running state

# ── Load model once at startup ────────────────────────────────
print(f"[INFO] Loading model : {MODEL_PATH}")
model = YOLO(MODEL_PATH)
# Warm-up pass — makes the first real frame fast
_dummy = np.zeros((INFER_SIZE, INFER_SIZE, 3), dtype=np.uint8)
model.predict(source=_dummy, conf=CONFIDENCE_THRESHOLD,
              imgsz=INFER_SIZE, device="cpu", verbose=False)
print("[INFO] Model ready.\n")


# ─────────────────────────────────────────────────────────────
#  Graceful Ctrl+C shutdown
# ─────────────────────────────────────────────────────────────
def _handle_sigint(sig, frame):
    print("\n[INFO] Ctrl+C received — shutting down cleanly…")
    stop_event.set()
    paused_event.set()   # unblock generator thread so it can exit
    time.sleep(0.8)      # give camera time to release
    import os
    os._exit(0)

signal.signal(signal.SIGINT, _handle_sigint)


# ─────────────────────────────────────────────────────────────
#  Frame generator
# ─────────────────────────────────────────────────────────────
def generate_frames():
    """Capture -> YOLO -> draw -> yield MJPEG. Respects pause and stop events."""
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open webcam {WEBCAM_INDEX}. Try index 1 or 2.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    BOX_COLOR  = (0, 255, 80)
    TEXT_COLOR = (255, 255, 255)
    WARN_COLOR = (0, 0, 200)

    prev_time    = time.time()
    frame_count  = 0
    last_results = []    # cache last YOLO output for skipped frames
    pause_frame  = None  # cached dark frame shown when paused

    try:
        while not stop_event.is_set():

            # ── PAUSED: show still dark frame ─────────────────
            if not paused_event.is_set():
                if pause_frame is None:
                    ret, f = cap.read()
                    if ret:
                        pause_frame = f.copy()
                        overlay = np.zeros_like(pause_frame)
                        pause_frame = cv2.addWeighted(pause_frame, 0.25, overlay, 0.75, 0)
                        cv2.putText(pause_frame, "PAUSED",
                                    (pause_frame.shape[1]//2 - 110,
                                     pause_frame.shape[0]//2),
                                    cv2.FONT_HERSHEY_SIMPLEX, 2.2,
                                    (80, 80, 80), 4)
                if pause_frame is not None:
                    _, buf = cv2.imencode(".jpg", pause_frame,
                                         [cv2.IMWRITE_JPEG_QUALITY, 60])
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                           + buf.tobytes() + b"\r\n")
                time.sleep(0.08)
                continue

            pause_frame = None   # reset so next pause gets a fresh frame

            # ── Read frame ────────────────────────────────────
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame_count += 1
            animal_detected = False
            detections      = []

            # ── YOLO inference (with frame skipping for speed) ─
            if frame_count % (SKIP_FRAMES + 1) == 0:
                last_results = model.predict(
                    source  = frame,
                    conf    = CONFIDENCE_THRESHOLD,
                    imgsz   = INFER_SIZE,
                    device  = "cpu",
                    verbose = False,
                )

            # ── Draw cached results on every frame ────────────
            for result in last_results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    class_id   = int(box.cls[0])
                    class_name = model.names[class_id]
                    confidence = float(box.conf[0])

                    animal_detected = True
                    detections.append({
                        "class": class_name,
                        "confidence": round(confidence, 2)
                    })

                    cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)
                    label = f"{class_name}  {confidence*100:.0f}%"
                    (lw, lh), bl = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(frame,
                                  (x1, y1 - lh - bl - 4), (x1 + lw, y1),
                                  BOX_COLOR, -1)
                    cv2.putText(frame, label, (x1, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)

            if animal_detected:
                print("WARNING: Animal detected on road!")
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 44),
                              WARN_COLOR, -1)
                cv2.putText(frame, "WARNING: Animal detected on road!",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (255, 255, 255), 2)

            # FPS overlay
            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time
            cv2.putText(frame, f"FPS: {fps:.1f}",
                        (10, frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)

            with state_lock:
                latest_status["animal_detected"] = animal_detected
                latest_status["detections"]      = detections
                latest_status["fps"]             = round(fps, 1)

            _, buffer = cv2.imencode(".jpg", frame,
                                     [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + buffer.tobytes() + b"\r\n")

    finally:
        cap.release()
        print("[INFO] Camera released cleanly.")


# ─────────────────────────────────────────────────────────────
#  HTML Template
# ─────────────────────────────────────────────────────────────
HOME_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Animal Road Detection</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg:     #050a0f;
      --panel:  #0c1520;
      --border: #1a3040;
      --accent: #00e676;
      --warn:   #ff3d3d;
      --pause:  #f0b429;
      --text:   #c8dde8;
      --dim:    #4a6070;
      --mono:   'Share Tech Mono', monospace;
      --sans:   'Rajdhani', sans-serif;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { background:var(--bg); color:var(--text); font-family:var(--sans);
           min-height:100vh; display:flex; flex-direction:column; }

    header { display:flex; align-items:center; gap:14px; padding:16px 28px;
             border-bottom:1px solid var(--border); background:var(--panel); }
    .logo { width:36px; height:36px; background:var(--accent);
            clip-path:polygon(50% 0%,100% 25%,100% 75%,50% 100%,0% 75%,0% 25%);
            display:flex; align-items:center; justify-content:center;
            font-size:17px; font-weight:700; color:#000; }
    header h1 { font-size:1.4rem; font-weight:700; letter-spacing:2px;
                text-transform:uppercase; color:#fff; }
    header h1 span { color:var(--accent); }
    .hright { margin-left:auto; font-family:var(--mono); font-size:.7rem; color:var(--dim); }

    main { flex:1; display:grid; grid-template-columns:1fr 290px; }

    .vpanel { padding:20px; border-right:1px solid var(--border); }
    .vwrap { position:relative; border:2px solid var(--border); border-radius:4px;
             overflow:hidden; background:#000; line-height:0; }
    .vwrap img { width:100%; display:block; }
    .vwrap::before,.vwrap::after { content:''; position:absolute; width:22px; height:22px; z-index:10; }
    .vwrap::before { top:-1px;left:-1px; border-top:3px solid var(--accent); border-left:3px solid var(--accent); }
    .vwrap::after  { bottom:-1px;right:-1px; border-bottom:3px solid var(--accent); border-right:3px solid var(--accent); }

    /* Pause overlay on top of video */
    .pause-overlay {
      display:none; position:absolute; inset:0; background:rgba(0,0,0,.6);
      align-items:center; justify-content:center; z-index:20;
      font-family:var(--mono); font-size:2.2rem; color:var(--pause); letter-spacing:5px;
    }
    .pause-overlay.on { display:flex; }

    /* Controls row */
    .controls { display:flex; align-items:center; gap:10px; margin-top:14px; flex-wrap:wrap; }
    .btn { display:inline-flex; align-items:center; gap:6px; padding:9px 20px;
           border:none; border-radius:3px; font-family:var(--sans); font-size:.92rem;
           font-weight:700; letter-spacing:1px; cursor:pointer;
           transition:opacity .15s, transform .1s; }
    .btn:active { transform:scale(.97); }
    .btn-pause  { background:var(--pause); color:#000; }
    .btn-resume { background:var(--accent); color:#000; }
    .btn-stop   { background:#180a0a; color:var(--warn); border:1px solid var(--warn); }
    .btn-stop:hover { background:var(--warn); color:#fff; }
    .hint { font-family:var(--mono); font-size:.68rem; color:var(--dim); margin-left:auto; }

    /* Warning */
    .warnbar { display:none; align-items:center; gap:10px; margin-top:12px;
               padding:9px 14px; background:rgba(255,61,61,.12); border:1px solid var(--warn);
               border-radius:3px; color:var(--warn); font-weight:700; font-size:.92rem;
               letter-spacing:1px; animation:pulse 1s infinite alternate; }
    .warnbar.on { display:flex; }
    @keyframes pulse { from{opacity:.7} to{opacity:1} }
    .wdot { width:10px; height:10px; border-radius:50%; background:var(--warn); flex-shrink:0; }

    /* Sidebar */
    .sidebar { padding:20px 16px; display:flex; flex-direction:column; gap:16px; }
    .card { background:var(--panel); border:1px solid var(--border); border-radius:4px; padding:14px; }
    .ctitle { font-size:.67rem; font-family:var(--mono); letter-spacing:2px;
              color:var(--dim); text-transform:uppercase; margin-bottom:10px; }
    .srow { display:flex; justify-content:space-between; align-items:center;
            padding:5px 0; border-bottom:1px solid var(--border); font-size:.87rem; }
    .srow:last-child { border-bottom:none; }
    .sval { font-family:var(--mono); color:var(--accent); font-size:.92rem; }

    #dlist { font-family:var(--mono); font-size:.75rem; min-height:48px; color:var(--dim); }
    .ditem { display:flex; justify-content:space-between; padding:5px 0;
             border-bottom:1px solid var(--border); color:var(--text); }
    .ditem:last-child { border-bottom:none; }
    .dconf { color:var(--accent); }

    .badge { display:inline-flex; align-items:center; gap:6px; padding:3px 9px;
             border-radius:2px; font-size:.7rem; font-family:var(--mono);
             text-transform:uppercase; letter-spacing:1px; }
    .badge.clear  { background:rgba(0,230,118,.1); color:var(--accent); border:1px solid var(--accent); }
    .badge.alert  { background:rgba(255,61,61,.12); color:var(--warn);   border:1px solid var(--warn); animation:pulse 1s infinite alternate; }
    .badge.paused { background:rgba(240,180,41,.1); color:var(--pause);  border:1px solid var(--pause); }
    .bdot { width:7px; height:7px; border-radius:50%; background:currentColor; }

    footer { padding:10px 28px; border-top:1px solid var(--border);
             font-family:var(--mono); font-size:.67rem; color:var(--dim);
             display:flex; justify-content:space-between; }
  </style>
</head>
<body>

<header>
  <div class="logo">A</div>
  <h1>Animal <span>Road</span> Detection</h1>
  <div class="hright">YOLOv8n &nbsp;·&nbsp; imgsz {{ infer_size }} &nbsp;·&nbsp; CPU &nbsp;·&nbsp; Iriun cam</div>
</header>

<main>
  <div class="vpanel">
    <div class="vwrap">
      <img src="/video" alt="Live Detection" id="stream">
      <div class="pause-overlay" id="poverlay">⏸ PAUSED</div>
    </div>

    <div class="controls">
      <button class="btn btn-pause" id="pbtn" onclick="togglePause()">⏸ Pause</button>
      <button class="btn btn-stop"  onclick="stopServer()">⏹ Stop Server</button>
      <span class="hint">Ctrl+C in terminal also stops cleanly</span>
    </div>

    <div class="warnbar" id="warnbar">
      <div class="wdot"></div>
      ⚠ WARNING — ANIMAL DETECTED ON ROAD
    </div>
  </div>

  <aside class="sidebar">
    <div class="card">
      <div class="ctitle">System Status</div>
      <div class="srow"><span>Model</span><span class="sval">YOLOv8n</span></div>
      <div class="srow"><span>Infer size</span><span class="sval">{{ infer_size }}px</span></div>
      <div class="srow"><span>Frame skip</span><span class="sval">{{ skip_frames }}</span></div>
      <div class="srow"><span>FPS</span><span class="sval" id="fps">—</span></div>
      <div class="srow">
        <span>Road Status</span>
        <span id="sbadge"><span class="badge clear"><span class="bdot"></span>CLEAR</span></span>
      </div>
    </div>

    <div class="card">
      <div class="ctitle">Live Detections</div>
      <div id="dlist">No animals detected.</div>
    </div>

    <div class="card">
      <div class="ctitle">Camera</div>
      <div style="font-family:var(--mono);font-size:.73rem;line-height:1.9;color:var(--dim);">
        Iriun index: <span style="color:var(--accent)">{{ webcam_index }}</span><br>
        Change WEBCAM_INDEX<br>in app.py if wrong camera.
      </div>
    </div>
  </aside>
</main>

<footer>
  <span>Animal Road Detection — College Mini Project</span>
  <span id="clock">—</span>
</footer>

<script>
  let paused = false;

  async function togglePause() {
    const r  = await fetch('/pause', { method: 'POST' });
    const d  = await r.json();
    paused   = d.paused;
    const btn = document.getElementById('pbtn');
    const ov  = document.getElementById('poverlay');
    if (paused) {
      btn.textContent = '▶ Resume';
      btn.className   = 'btn btn-resume';
      ov.classList.add('on');
    } else {
      btn.textContent = '⏸ Pause';
      btn.className   = 'btn btn-pause';
      ov.classList.remove('on');
    }
  }

  async function stopServer() {
    if (!confirm('Stop the detection server?')) return;
    try { await fetch('/stop', { method: 'POST' }); } catch(e) {}
    document.body.innerHTML =
      '<div style="display:flex;height:100vh;align-items:center;justify-content:center;' +
      'background:#050a0f;color:#4a6070;font-family:monospace;font-size:1.1rem;">' +
      'Server stopped. You can close this tab.</div>';
  }

  async function poll() {
    try {
      const d = await (await fetch('/status')).json();
      document.getElementById('fps').textContent =
        paused ? '— paused' : d.fps + ' fps';

      const wb = document.getElementById('warnbar');
      const sb = document.getElementById('sbadge');
      if (paused) {
        wb.classList.remove('on');
        sb.innerHTML = '<span class="badge paused"><span class="bdot"></span>PAUSED</span>';
        document.getElementById('dlist').innerHTML =
          '<span style="color:var(--pause)">Detection paused.</span>';
        return;
      }
      if (d.animal_detected) {
        wb.classList.add('on');
        sb.innerHTML = '<span class="badge alert"><span class="bdot"></span>ALERT</span>';
      } else {
        wb.classList.remove('on');
        sb.innerHTML = '<span class="badge clear"><span class="bdot"></span>CLEAR</span>';
      }
      document.getElementById('dlist').innerHTML = d.detections.length
        ? d.detections.map(x =>
            `<div class="ditem"><span>${x.class}</span>
             <span class="dconf">${(x.confidence*100).toFixed(0)}%</span></div>`
          ).join('')
        : '<span style="color:var(--dim)">No animals detected.</span>';
    } catch(e) {}
  }

  setInterval(poll, 800);
  setInterval(() => {
    document.getElementById('clock').textContent = new Date().toLocaleTimeString();
  }, 1000);
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────────────────────
#  Flask Routes
# ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HOME_HTML,
                                  webcam_index=WEBCAM_INDEX,
                                  infer_size=INFER_SIZE,
                                  skip_frames=SKIP_FRAMES)

@app.route("/video")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/status")
def get_status():
    with state_lock:
        return jsonify(latest_status)

@app.route("/pause", methods=["POST"])
def toggle_pause():
    """Toggle pause / resume."""
    if paused_event.is_set():          # currently running → pause
        paused_event.clear()
        paused = True
        print("[INFO] Detection PAUSED.")
    else:                              # currently paused → resume
        paused_event.set()
        paused = False
        print("[INFO] Detection RESUMED.")
    with state_lock:
        latest_status["paused"]          = paused
        latest_status["animal_detected"] = False
        latest_status["detections"]      = []
    return jsonify({"paused": paused})

@app.route("/stop", methods=["POST"])
def stop_server():
    """Graceful stop from the browser."""
    print("[INFO] Stop requested from browser.")
    stop_event.set()
    paused_event.set()
    import threading as _t
    _t.Timer(0.5, lambda: __import__("os")._exit(0)).start()
    return jsonify({"stopped": True})


# ─────────────────────────────────────────────────────────────
#  Entry Point
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Animal Road Detection — Flask Web App")
    print("=" * 60)
    print(f"\n  Webcam index : {WEBCAM_INDEX}")
    print(f"  Model        : {MODEL_PATH}")
    print(f"  Infer size   : {INFER_SIZE}px  (faster than 640)")
    print(f"  Frame skip   : every {SKIP_FRAMES + 1} frames")
    print(f"\n  Open  →  http://127.0.0.1:5000")
    print(f"\n  Stop  →  Press Ctrl+C here  OR  click Stop in browser")
    print("=" * 60 + "\n")

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
