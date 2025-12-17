import cv2
import os
import numpy as np
import csv
from datetime import datetime

# ================== PATHS ==================
DATASET_PATH = "dataset"
ATTENDANCE_FILE = "attendance.csv"

print("📂 Loading dataset...")

# ================== FACE DETECTOR ==================
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

faces = []
ids = []
labels = {}
label_id = 0

# ================== LOAD DATA ==================
for person in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person)
    if not os.path.isdir(person_path):
        continue

    labels[label_id] = person

    for image_name in os.listdir(person_path):
        image_path = os.path.join(person_path, image_name)

        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        detected_faces = face_detector.detectMultiScale(img, 1.3, 5)

        for (x, y, w, h) in detected_faces:
            faces.append(img[y:y+h, x:x+w])
            ids.append(label_id)

    label_id += 1

if len(faces) == 0:
    print("❌ No faces found in dataset")
    exit()

print("✅ Training data loaded")

# ================== TRAIN MODEL ==================
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(ids))

print("✅ Model trained successfully")

# ================== ATTENDANCE ==================
def mark_attendance(name):
    with open(ATTENDANCE_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        time_now = datetime.now().strftime("%H:%M:%S")
        writer.writerow([name, time_now])

# ================== CAMERA ==================
cap = cv2.VideoCapture(0)
print("📷 Camera started. Press 'Q' to quit.")

marked = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces_detected = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces_detected:
        face_img = gray[y:y+h, x:x+w]
        id_, confidence = recognizer.predict(face_img)

        # LOWER confidence = better match
        if confidence < 70:
            name = labels[id_]
            color = (0, 255, 0)

            if name not in marked:
                mark_attendance(name)
                marked.add(name)
        else:
            name = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(
            frame,
            f"{name}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

    cv2.imshow("Face Recognition Attendance", frame)

    # ✅ MAC FIX FOR QUIT
    key = cv2.waitKey(1)
    if key == ord('q') or key == ord('Q'):
        print("🛑 Quit pressed")
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Program ended")
