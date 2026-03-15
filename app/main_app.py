# app/main_app.py
import os
import cv2
import time
import threading
import numpy as np
from collections import deque
from flask import Flask, render_template, Response, jsonify, request
import scipy.signal as sps

# optional FER import
try:
    from fer import FER
except Exception as e:
    FER = None
    print("FER not available:", e)

# ---------- CONFIG ----------
CAMERA_FPS = 30                
AI_FPS = 5                     
COLOR_BUFFER_LEN = 250         
MIN_FACE_FOR_FER = 128         
DETECT_SPike_ABS = 15.0        
DETECT_SPike_PCT = 0.20        
BASELINE_CAPTURE_SECONDS = 10  

# ---------- GLOBALS ----------
output_frame = None
status_lock = threading.Lock()
current_hr = None
current_emotion = "unknown"
processing_enabled = True   
baseline_value = None       
baseline_buffer = deque(maxlen=300)  
capturing_baseline = False
hr_buffer = deque(maxlen=10)  

cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
face_cascade = cv2.CascadeClassifier(cascade_path)

emotion_detector = None
if FER is not None:
    try:
        emotion_detector = FER(mtcnn=True)
    except Exception:
        try:
            emotion_detector = FER(mtcnn=False)
        except Exception:
            emotion_detector = None

color_buffer = deque(maxlen=COLOR_BUFFER_LEN)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

app = Flask(__name__)

def processing_thread():
    global output_frame, current_hr, current_emotion, color_buffer

    last_ai_time = 0
    ai_interval = 1.0 / AI_FPS
    
    target_box = None
    current_box = None
    alpha = 0.2  
    
    # NEW: Memory timer for when the AI temporarily loses the face
    face_lost_time = None 

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        small = cv2.resize(frame, (0,0), fx=0.6, fy=0.6)
        now = time.time()
        
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        
        if processing_enabled:
            # --- 1. SLOW BLOCK: Heavy AI (Runs 5 times a sec) ---
            if now - last_ai_time >= ai_interval:
                last_ai_time = now
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))
                
                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
                    target_box = [float(x), float(y), float(w), float(h)]
                    face_lost_time = None # Reset the lost timer!
                    
                    # Emotion AI
                    if emotion_detector is not None and max(w, h) >= MIN_FACE_FOR_FER:
                        try:
                            face_crop = small[y:y+h, x:x+w].copy() 
                            rgb_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                            results = emotion_detector.detect_emotions(rgb_face)
                            if results and len(results) > 0:
                                emotions = results[0].get("emotions", {}) or {}
                                if emotions:
                                    with status_lock:
                                        current_emotion = max(emotions, key=emotions.get)
                        except Exception:
                            pass
                else:
                    # If we don't see a face, wait 2 seconds before giving up and wiping data
                    if face_lost_time is None:
                        face_lost_time = now
                    elif now - face_lost_time > 2.0:
                        target_box = None
                        current_box = None
                        color_buffer.clear()
                        hr_buffer.clear()
                        with status_lock:
                            current_hr = None

            # --- 2. FAST BLOCK: Color Extraction & Math (Runs every frame) ---
            if target_box is not None:
                if current_box is None:
                    current_box = list(target_box)
                else:
                    for i in range(4):
                        current_box[i] = current_box[i] + alpha * (target_box[i] - current_box[i])
                
                sx, sy, sw, sh = [int(v) for v in current_box]
                
                # Color extraction
                fh_h = max(int(sh * 0.35), 10)
                h_img, w_img = small.shape[:2]
                fh_y = max(0, sy); fh_x = max(0, sx)
                fh_w = max(0, min(sw, w_img - fh_x))
                fh_h = max(0, min(fh_h, h_img - fh_y))
                
                forehead = small[fh_y:fh_y + fh_h, fh_x:fh_x + fh_w]
                
                if forehead.size > 0:
                    try:
                        ycrcb = cv2.cvtColor(forehead, cv2.COLOR_BGR2YCrCb)
                        lower = np.array([0,135,85]); upper = np.array([255,180,135])
                        mask = cv2.inRange(ycrcb, lower, upper)
                        
                        if np.count_nonzero(mask) > 50:
                            mean_val = cv2.mean(forehead, mask=mask)
                        else:
                            mean_val = cv2.mean(forehead)
                            
                        color_buffer.append((mean_val[0], mean_val[1], mean_val[2]))
                    except Exception:
                        mean_val = cv2.mean(forehead)
                        color_buffer.append((mean_val[0], mean_val[1], mean_val[2]))

                # Heart Rate Math
                hr = None
                if len(color_buffer) >= COLOR_BUFFER_LEN:
                    colors = np.array(color_buffer) 
                    b = colors[:, 0]; g = colors[:, 1]; r = colors[:, 2]

                    Xs = 3.0 * r - 2.0 * g
                    Ys = 1.5 * r + g - 1.5 * b
                    Xs = (Xs - Xs.mean()) / (Xs.std() + 1e-8)
                    Ys = (Ys - Ys.mean()) / (Ys.std() + 1e-8)
                    S = Xs + Ys

                    S = sps.detrend(S)
                    S = sps.savgol_filter(S, window_length=9, polyorder=3)

                    nyq = 0.5 * CAMERA_FPS
                    low = 0.8 / nyq   # 48 BPM
                    high = 2.5 / nyq  # 150 BPM
                    try:
                        sos = sps.butter(3, [low, high], btype='band', output='sos')
                        Sf = sps.sosfiltfilt(sos, S)
                        
                        f, Pxx = sps.welch(Sf, fs=CAMERA_FPS, nperseg=min(256, len(Sf)))
                        idx_band = np.where((f >= 0.8) & (f <= 2.5))[0]
                        
                        if idx_band.size > 0:
                            idx_peak = idx_band[np.argmax(Pxx[idx_band])]
                            f_dom = f[idx_peak]
                            hr_candidate = float(round(f_dom * 60.0, 1))
                            if 48 <= hr_candidate <= 150:
                                hr = hr_candidate
                    except Exception:
                        pass

                if hr is not None:
                    hr_buffer.append(hr)
                    sorted_hr = sorted(list(hr_buffer))
                    if len(sorted_hr) >= 5:
                        trimmed_hr = sorted_hr[1:-1] 
                        hr_avg = sum(trimmed_hr) / len(trimmed_hr)
                    else:
                        hr_avg = sum(hr_buffer) / len(hr_buffer)
                        
                    with status_lock:
                        current_hr = round(hr_avg, 1)
                        if capturing_baseline and current_hr is not None:
                            baseline_buffer.append(current_hr)

        # --- 3. DRAWING BLOCK ---
        with status_lock:
            disp_hr = current_hr
            disp_emotion = current_emotion
            disp_baseline = baseline_value

        if current_box is not None:
            sx, sy, sw, sh = [int(v) for v in current_box]
            cv2.rectangle(small, (sx,sy), (sx+sw, sy+sh), (0,255,0), 2)
            cv2.putText(small, disp_emotion, (sx, max(0,sy-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        if disp_hr is not None:
            cv2.putText(small, f"Heart Rate: {disp_hr}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2)
        if disp_baseline is not None:
            cv2.putText(small, f"Baseline: {disp_baseline}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,120), 2)
        cv2.putText(small, f"Emotion: {disp_emotion}", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 2)

        with status_lock:
            output_frame = small.copy()

        time.sleep(0.005)

def generate_mjpeg():
    global output_frame
    while True:
        with status_lock:
            if output_frame is None:
                blank = np.zeros((320,420,3), dtype=np.uint8)
                flag, encodedImage = cv2.imencode(".jpg", blank)
            else:
                flag, encodedImage = cv2.imencode(".jpg", output_frame)
        if not flag:
            continue
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + bytearray(encodedImage) + b'\r\n')
        time.sleep(0.03)

def baseline_capture_worker(duration_seconds=BASELINE_CAPTURE_SECONDS):
    global capturing_baseline, baseline_value
    capturing_baseline = True
    baseline_buffer.clear()
    start = time.time()
    while time.time() - start < duration_seconds:
        time.sleep(0.5)
    samples = [v for v in list(baseline_buffer) if v is not None]
    if len(samples) >= 3:
        baseline_value = round(sum(samples) / len(samples), 1)
    else:
        baseline_value = None
    capturing_baseline = False

# ------------- Flask routes -------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(generate_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/status")
def status():
    with status_lock:
        hr = current_hr
        emo = current_emotion
        base = baseline_value
    
    spike = False
    delta = None
    pct = None
    if hr is not None and base is not None:
        delta = round(hr - base, 1)
        pct = round((delta / base) if base else 0.0, 3)
        if abs(delta) >= DETECT_SPike_ABS or abs(pct) >= DETECT_SPike_PCT:
            spike = True
            
    return jsonify({
        "hr": hr,
        "emotion": emo,
        "baseline": base,
        "spike": spike,
        "delta": delta,
        "delta_pct": pct,
        "processing": processing_enabled,
        "capturing_baseline": capturing_baseline
    })

@app.route("/start", methods=["POST"])
def start_processing():
    global processing_enabled
    processing_enabled = True
    return jsonify({"ok": True, "processing": processing_enabled})

@app.route("/stop", methods=["POST"])
def stop_processing():
    global processing_enabled
    processing_enabled = False
    return jsonify({"ok": True, "processing": processing_enabled})

@app.route("/capture_baseline", methods=["POST"])
def capture_baseline():
    global capturing_baseline
    if capturing_baseline:
        return jsonify({"ok": False, "message": "Already capturing baseline"})
    t = threading.Thread(target=baseline_capture_worker, args=(BASELINE_CAPTURE_SECONDS,), daemon=True)
    t.start()
    return jsonify({"ok": True, "message": f"Capturing baseline for {BASELINE_CAPTURE_SECONDS} seconds"})

@app.route("/set_baseline", methods=["POST"])
def set_baseline():
    global baseline_value
    try:
        payload = request.get_json(silent=True) or {}
        val = payload.get("baseline") if isinstance(payload, dict) else None
        if val is None:
            val = request.values.get("baseline")
        val = float(val)
        if not (30 <= val <= 200):
            return jsonify({"ok": False, "message": "Baseline out of plausible range"}), 400
        baseline_value = round(val, 1)
        return jsonify({"ok": True, "baseline": baseline_value})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400

@app.route("/reset_baseline", methods=["POST"])
def reset_baseline():
    global baseline_value
    baseline_value = None
    return jsonify({"ok": True})

if __name__ == "__main__":
    t = threading.Thread(target=processing_thread, daemon=True)
    t.start()
    app.run(host="0.0.0.0", port=5555, debug=False, threaded=True)