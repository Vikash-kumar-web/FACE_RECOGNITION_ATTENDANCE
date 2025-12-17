import cv2
import os
import time

# Settings
DATASET = "dataset"
IMAGES_PER_POSE = 10
POSES = ["LOOK STRAIGHT", "TURN LEFT", "TURN RIGHT"]

os.makedirs(DATASET, exist_ok=True)

name = input("Enter person name: ").strip()
person_path = os.path.join(DATASET, name)
os.makedirs(person_path, exist_ok=True)

# Camera and face detector
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

print("📸 Face registration started")
print("Follow the on-screen instructions")

img_count = 0

# Main loop
for pose in POSES:
    print(f"\n➡️ {pose} (Get ready...)")
    time.sleep(3)  # TIME TO ADJUST FACE

    captured = 0
    while captured < IMAGES_PER_POSE:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        cv2.putText(
            frame,
            pose,
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))

            img_count += 1
            captured += 1

            cv2.imwrite(
                f"{person_path}/{img_count}.jpg",
                face
            )

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            time.sleep(0.3)  # PREVENT FAST CAPTURE

        cv2.imshow("Face Registration", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            cap.release()
            cv2.destroyAllWindows()
            exit()

# Cleanup
cap.release()
cv2.destroyAllWindows()

print("\n✅ Face registration completed successfully")
print(f"Saved {img_count} images for {name}")
