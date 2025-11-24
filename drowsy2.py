# improved_drowsiness_detect_with_MAR.py
import cv2
import numpy as np
import time
import winsound
import json
from collections import deque
from tensorflow.keras.models import load_model
import mediapipe as mp
from scipy.spatial import distance as dist

# ---------- SETTINGS ----------
MODEL_PATH = "drowsiness_model.h5"
IMG_SIZE = 64
SMOOTHING_FRAMES = 6
REQUIRED_CONS_FRAMES = 3
CONF_THRESHOLD = 0.45    
ALERT_TIME = 5
ALERT_COOLDOWN = 5
MOUTH_MAR_THRESHOLD = 0.55
MAR_THRESHOLD_MEDIAPIPE = 0.6
LABEL_MAP_FILE = "label_map.json"

# ---------- Load model ----------
model = load_model(MODEL_PATH, compile=False)
num_classes = model.output_shape[-1]
print("Model output classes:", num_classes)

default_classes = {0: "Closed_Eyes", 1: "Open_Eyes"}
for i in range(2, num_classes):
    default_classes.setdefault(i, f"Class_{i}")
if num_classes >= 3:
    default_classes.setdefault(2, "Yawning")

try:
    with open(LABEL_MAP_FILE, "r") as f:
        label_map = json.load(f)
    label_map = {int(k): v for k, v in label_map.items()}
    print("Loaded label map:", label_map)
except Exception:
    label_map = default_classes.copy()
    print("Using default label map:", label_map)

# ---------- Haar cascades ----------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
mouth_cascade= cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

# ---------- MediaPipe Face Mesh Setup ----------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)

# ---------- runtime state ----------
cap = cv2.VideoCapture(0)
preds_deque = deque(maxlen=SMOOTHING_FRAMES)
state_deque = deque(maxlen=REQUIRED_CONS_FRAMES)

eye_closed_start = None
yawn_start = None
last_alert_time = {"Closed_Eyes": 0, "Yawning": 0}

# ---------- Functions ----------
def preprocess_for_model(img):
    try:
        r = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    except Exception:
        return None
    r = cv2.cvtColor(r, cv2.COLOR_BGR2RGB)
    r = r.astype("float32") / 255.0
    return np.expand_dims(r, axis=0)

def save_label_map():
    with open(LABEL_MAP_FILE, "w") as f:
        json.dump({str(k): v for k, v in label_map.items()}, f)

# ---------- MediaPipe MAR ----------
MOUTH = [61, 81, 91, 84, 17, 314, 405, 321, 375, 291]
def calculate_mar(landmarks, image_w, image_h):
    mouth_points = [(int(landmarks[i].x * image_w), int(landmarks[i].y * image_h)) for i in MOUTH]
    A = dist.euclidean(mouth_points[2], mouth_points[8])
    B = dist.euclidean(mouth_points[4], mouth_points[6])
    C = dist.euclidean(mouth_points[0], mouth_points[5])
    mar = (A + B) / (2.0 * C)
    return mar

print("Controls: q=quit, c=Closed_Eyes, o=Open_Eyes, y=Yawning")
print("Watch on-screen probabilities to debug/class-map.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    crop_preds = []

    # ---------- MediaPipe MAR ----------
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    mar_mediapipe = 0.0
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            mar_mediapipe = calculate_mar(face_landmarks.landmark, w, h)
            cv2.putText(frame, f"MAR: {mar_mediapipe:.2f}", (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # ---------- Face detection ----------
    if len(faces) == 0:
        preds_deque.append(np.zeros(num_classes))
    else:
        x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        cv2.rectangle(frame, (x, y), (x+fw, y+fh), (255, 0, 0), 2)
        face_roi_color = frame[y:y+fh, x:x+fw]
        face_roi_gray  = gray[y:y+fh, x:x+fw]

        face_input = preprocess_for_model(face_roi_color)
        if face_input is not None:
            p_face = model.predict(face_input, verbose=0)[0]
            crop_preds.append(p_face)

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
            mouth_mar = mh / (mw + 1e-6)

        # ---------- Yawn index ----------
        yawn_idx = None
        for idx, lab in label_map.items():
            if "yawn" in lab.lower() or "yaw" in lab.lower():
                yawn_idx = idx
                break
        if yawn_idx is None:
            yawn_idx = 2 if num_classes > 2 else None

        # ---------- Combine MAR detections ----------
        if ((mouth_mar > MOUTH_MAR_THRESHOLD) or (mar_mediapipe > MAR_THRESHOLD_MEDIAPIPE)) and yawn_idx is not None:
            synth = np.zeros(num_classes)
            synth[yawn_idx] = 0.95
            crop_preds.append(synth)
            cv2.putText(frame, f"Yawn via MAR:{max(mouth_mar, mar_mediapipe):.2f}", (x, y+fh+15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,150,255), 2)

        if len(crop_preds) > 0:
            avg_crop_pred = np.mean(crop_preds, axis=0)
            preds_deque.append(avg_crop_pred)
        else:
            preds_deque.append(np.zeros(num_classes))

    # ---------- smoothing + stability ----------
    smoothed_pred = np.mean(np.array(preds_deque), axis=0)
    label_idx = int(np.argmax(smoothed_pred))
    conf = float(np.max(smoothed_pred))
    state_label = label_map.get(label_idx, default_classes.get(label_idx, f"Class_{label_idx}"))
    state_deque.append(state_label)
    is_stable = (len(state_deque) == REQUIRED_CONS_FRAMES and all(s == state_label for s in state_deque))

    now = time.time()
    if is_stable and conf >= CONF_THRESHOLD:
        # ---- Eyes Closed ----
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

        # ---- Yawning ----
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

    # ---------- Debug info ----------
    prob_texts = []
    for i in range(num_classes):
        lab = label_map.get(i, default_classes.get(i, f"Class_{i}"))
        prob_texts.append(f"{lab}:{smoothed_pred[i]:.2f}")
    debug_txt = " | ".join(prob_texts)
    cv2.putText(frame, debug_txt, (10, h-20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, f"STATE: {state_label} ({conf:.2f}){' STABLE' if is_stable else ''}", (10, h-45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0) if is_stable else (0, 120, 255), 2)

    cv2.imshow("Drowsiness+Yawn (CNN + MAR Hybrid)", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        label_map[label_idx] = "Closed_Eyes"
        save_label_map()
        print("Mapped index", label_idx, "-> Closed_Eyes")
    elif key == ord('o'):
        label_map[label_idx] = "Open_Eyes"
        save_label_map()
        print("Mapped index", label_idx, "-> Open_Eyes")
    elif key == ord('y'):
        label_map[label_idx] = "Yawning"
        save_label_map()
        print("Mapped index", label_idx, "-> Yawning")

cap.release()
cv2.destroyAllWindows()
