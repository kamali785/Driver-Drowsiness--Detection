import cv2
import numpy as np
import time
import winsound
from tensorflow.keras.models import load_model

# Load cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
mouth_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

# Load trained CNN
model = load_model("drowsiness_model.h5", compile=False)

cap = cv2.VideoCapture(0)

# --- Timers ---
eye_closed_start = None
yawn_start = None
ALERT_TIME = 5  # seconds

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        # ----------------- EYE DETECTION -----------------
        eyes = eye_cascade.detectMultiScale(roi_gray)
        eyes = sorted(eyes, key=lambda e: e[2]*e[3], reverse=True)[:2]

        predictions = []
        for (ex, ey, ew, eh) in eyes:
            eye = roi_color[ey:ey+eh, ex:ex+ew]
            eye_img = cv2.resize(eye, (64, 64))
            eye_img = cv2.cvtColor(eye_img, cv2.COLOR_BGR2RGB)
            eye_img = eye_img.astype("float32") / 255.0
            eye_img = np.expand_dims(eye_img, axis=0)

            pred = model.predict(eye_img, verbose=0)[0]
            label = np.argmax(pred)
            confidence = np.max(pred)

            if confidence > 0.8:
                predictions.append(label)

            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

        if len(predictions) > 0:
            status = "Eyes Open" if predictions.count(1) > predictions.count(0) else "Eyes Closed"
            cv2.putText(frame, status, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            # --- Timer logic for Eyes ---
            if status == "Eyes Closed":
                if eye_closed_start is None:
                    eye_closed_start = time.time()
                elapsed = int(time.time() - eye_closed_start)
                cv2.putText(frame, f"Eyes Closed: {elapsed}s", (x, y-40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)

                if elapsed >= ALERT_TIME:
                    winsound.Beep(2500, 800)
                    cv2.putText(frame, "ALERT! WAKE UP", (x, y+h+60),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            else:
                eye_closed_start = None

        # ----------------- MOUTH DETECTION (YAWN) -----------------
        mouths = mouth_cascade.detectMultiScale(roi_gray, scaleFactor=1.7, minNeighbors=22)
        if len(mouths) > 0:
            (mx, my, mw, mh) = max(mouths, key=lambda m: m[2]*m[3])
            mouth = roi_color[my:my+mh, mx:mx+mw]

            mouth_img = cv2.resize(mouth, (64, 64))
            mouth_img = cv2.cvtColor(mouth_img, cv2.COLOR_BGR2RGB)
            mouth_img = mouth_img.astype("float32") / 255.0
            mouth_img = np.expand_dims(mouth_img, axis=0)

            pred = model.predict(mouth_img, verbose=0)[0]
            label = np.argmax(pred)
            confidence = np.max(pred)

            if confidence > 0.8:
                if label == 2:  # assuming class index 2 = yawn
                    cv2.putText(frame, "Yawning", (x, y+h+30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                    # --- Timer logic for Yawn ---
                    if yawn_start is None:
                        yawn_start = time.time()
                    elapsed_yawn = int(time.time() - yawn_start)
                    cv2.putText(frame, f"Yawn: {elapsed_yawn}s", (x, y+h+55),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)

                    if elapsed_yawn >= ALERT_TIME:
                        winsound.Beep(2000, 700)
                        cv2.putText(frame, "ALERT! YAWNING", (x, y+h+85),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                else:
                    yawn_start = None
            else:
                yawn_start = None

            cv2.rectangle(roi_color, (mx, my), (mx+mw, my+mh), (255, 255, 0), 2)
        else:
            yawn_start = None

    cv2.imshow("Drowsiness + Yawn Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
