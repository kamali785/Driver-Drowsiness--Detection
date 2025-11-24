# improved_drowsiness_detect.py
import cv2
import numpy as np
import time
import winsound
import json
from collections import deque
from tensorflow.keras.models import load_model

# ---------- SETTINGS ----------
MODEL_PATH = "drowsiness_model.h5"
IMG_SIZE = 64                 # image size your model expects (change if needed)
SMOOTHING_FRAMES = 6          # average over last N frames
REQUIRED_CONS_FRAMES = 3      # need this many consistent frames to accept a state
CONF_THRESHOLD = 0.45         # decision threshold on averaged prob
ALERT_TIME = 5                # seconds of sustained state before sound
ALERT_COOLDOWN = 5            # seconds between repeated alerts of same type
MOUTH_MAR_THRESHOLD = 0.55    # fallback mouth-open ratio threshold (mh/mw)
LABEL_MAP_FILE = "label_map.json"

# ---------- Load model ----------
model = load_model(MODEL_PATH, compile=False)
num_classes = model.output_shape[-1]
print("Model output classes:", num_classes)

# default guess — change if you *know* your training order
default_classes = {0: "Closed_Eyes", 1: "Open_Eyes"}
# if model has more classes, assign generic names
for i in range(2, num_classes):
    default_classes.setdefault(i, f"Class_{i}")
# give a best-guess for "Yawning" if there are >=3 classes
if num_classes >= 3:
    default_classes.setdefault(2, "Yawning")

# try to load saved label mapping (index -> label)
try:
    with open(LABEL_MAP_FILE, "r") as f:
        label_map = json.load(f)
    # keys in json are strings; convert to int
    label_map = {int(k): v for k, v in label_map.items()}
    print("Loaded label map:", label_map)
except Exception:
    label_map = default_classes.copy()
    print("Using default label map:", label_map)

# ---------- Haar cascades (face/crop detectors) ----------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
mouth_cascade= cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

# ---------- runtime state ----------
cap = cv2.VideoCapture(0)
preds_deque = deque(maxlen=SMOOTHING_FRAMES)
state_deque = deque(maxlen=REQUIRED_CONS_FRAMES)

eye_closed_start = None
yawn_start = None
last_alert_time = {"Closed_Eyes": 0, "Yawning": 0}

def preprocess_for_model(img):
    try:
        r = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    except Exception:
        # empty crop
        return None
    r = cv2.cvtColor(r, cv2.COLOR_BGR2RGB)
    r = r.astype("float32") / 255.0
    return np.expand_dims(r, axis=0)

def save_label_map():
    with open(LABEL_MAP_FILE, "w") as f:
        json.dump({str(k): v for k, v in label_map.items()}, f)

print("Controls: q=quit, c=map-current-index->Closed_Eyes, o=map->Open_Eyes, y=map->Yawning")
print("Watch on-screen probabilities to debug/class-map.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    crop_preds = []

    if len(faces) == 0:
        # no face: push zeros so smoothing still behaves
        preds_deque.append(np.zeros(num_classes))
    else:
        # use largest face
        x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        cv2.rectangle(frame, (x, y), (x+fw, y+fh), (255, 0, 0), 2)
        face_roi_color = frame[y:y+fh, x:x+fw]
        face_roi_gray  = gray[y:y+fh, x:x+fw]

        # 1) face crop prediction
        face_input = preprocess_for_model(face_roi_color)
        if face_input is not None:
            p_face = model.predict(face_input, verbose=0)[0]
            crop_preds.append(p_face)

        # 2) eyes crops (if detected) - try both eyes (largest two)
        eyes = eye_cascade.detectMultiScale(face_roi_gray, scaleFactor=1.1, minNeighbors=3)
        if len(eyes) > 0:
            eyes = sorted(eyes, key=lambda e: e[2]*e[3], reverse=True)[:2]
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(face_roi_color, (ex, ey), (ex+ew, ey+eh), (0,255,0), 1)
                eye_patch = face_roi_color[ey:ey+eh, ex:ex+ew]
                inp = preprocess_for_model(eye_patch)
                if inp is not None:
                    p_eye = model.predict(inp, verbose=0)[0]
                    crop_preds.append(p_eye)

        # 3) mouth crop (if detected)
        mouths = mouth_cascade.detectMultiScale(face_roi_gray, scaleFactor=1.7, minNeighbors=18)
        mouth_mar = 0.0
        if len(mouths) > 0:
            mx, my, mw, mh = max(mouths, key=lambda m: m[2]*m[3])
            cv2.rectangle(face_roi_color, (mx, my), (mx+mw, my+mh), (255,255,0), 1)
            mouth_patch = face_roi_color[my:my+mh, mx:mx+mw]
            inp = preprocess_for_model(mouth_patch)
            if inp is not None:
                p_mouth = model.predict(inp, verbose=0)[0]
                crop_preds.append(p_mouth)
            # simple mouth aspect fallback ratio (height/width)
            mouth_mar = mh / (mw + 1e-6)

        # If mouth seems wide open (simple fallback), synthesize a strong yawn vector
        # find yawn index in current label_map if possible
        yawn_idx = None
        for idx, lab in label_map.items():
            if "yawn" in lab.lower() or "yaw" in lab.lower():
                yawn_idx = idx
                break
        if yawn_idx is None:
            # fallback guess
            yawn_idx = 2 if num_classes > 2 else None

        if mouth_mar > MOUTH_MAR_THRESHOLD and yawn_idx is not None:
            synth = np.zeros(num_classes)
            synth[yawn_idx] = 0.95
            crop_preds.append(synth)
            cv2.putText(frame, f"MAR:{mouth_mar:.2f} (fallback yawn)", (x, y+fh+15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,150,255), 2)

        # combine current crops
        if len(crop_preds) > 0:
            avg_crop_pred = np.mean(crop_preds, axis=0)
            preds_deque.append(avg_crop_pred)
        else:
            preds_deque.append(np.zeros(num_classes))

    # ---------- smoothing across frames ----------
    smoothed_pred = np.mean(np.array(preds_deque), axis=0)
    label_idx = int(np.argmax(smoothed_pred))
    conf = float(np.max(smoothed_pred))
    state_label = label_map.get(label_idx, default_classes.get(label_idx, f"Class_{label_idx}"))

    # maintain quick stability deque (strings)
    state_deque.append(state_label)
    is_stable = (len(state_deque) == REQUIRED_CONS_FRAMES and all(s == state_label for s in state_deque))

    # ---------- handle timers & alerts only when stable ----------
    now = time.time()
    if is_stable and conf >= CONF_THRESHOLD:
        if "closed" in state_label.lower():
            if eye_closed_start is None:
                eye_closed_start = now
            elapsed = int(now - eye_closed_start)
            cv2.putText(frame, f"Eyes Closed: {elapsed}s", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)
            if elapsed >= ALERT_TIME and (now - last_alert_time["Closed_Eyes"] > ALERT_COOLDOWN):
                winsound.Beep(2500, 800)
                last_alert_time["Closed_Eyes"] = now
        else:
            eye_closed_start = None

        if "yawn" in state_label.lower():
            if yawn_start is None:
                yawn_start = now
            elapsed_yawn = int(now - yawn_start)
            cv2.putText(frame, f"Yawn: {elapsed_yawn}s", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
            if elapsed_yawn >= ALERT_TIME and (now - last_alert_time["Yawning"] > ALERT_COOLDOWN):
                winsound.Beep(2000, 700)
                last_alert_time["Yawning"] = now
        else:
            yawn_start = None
    else:
        pass

    # ---------- overlay debug info ----------
    prob_texts = []
    for i in range(num_classes):
        lab = label_map.get(i, default_classes.get(i, f"Class_{i}"))
        prob_texts.append(f"{lab}:{smoothed_pred[i]:.2f}")
    debug_txt = " | ".join(prob_texts)
    cv2.putText(frame, debug_txt, (10, h-20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.putText(frame, f"STATE: {state_label} ({conf:.2f}){' STABLE' if is_stable else ''}", (10, h-45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0) if is_stable else (0, 120, 255), 2)

    cv2.imshow("Drowsiness+Yawn (improved)", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):        # map current index -> Closed_Eyes
        label_map[label_idx] = "Closed_Eyes"
        save_label_map()
        print("Mapped index", label_idx, "-> Closed_Eyes")
    elif key == ord('o'):      # map -> Open_Eyes
        label_map[label_idx] = "Open_Eyes"
        save_label_map()
        print("Mapped index", label_idx, "-> Open_Eyes")
    elif key == ord('y'):      # map -> Yawning
        label_map[label_idx] = "Yawning"
        save_label_map()
        print("Mapped index", label_idx, "-> Yawning")

cap.release()
cv2.destroyAllWindows()
