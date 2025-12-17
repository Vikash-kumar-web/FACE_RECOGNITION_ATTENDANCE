# Import required libraries
import cv2              # For camera and face detection
import os               # For working with folders and files
import numpy as np      # For numerical operations
import pandas as pd     # For saving attendance in CSV file
from datetime import datetime  # For date and time

# Path where face images are stored
DATASET_PATH = "dataset"

# File where attendance will be saved
ATTENDANCE_FILE = "attendance.csv"

# Load pre-trained face detection model
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Create face recognizer using LBPH algorithm
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Lists to store face images and their labels
faces = []
labels = []

# Dictionary to map label numbers to person names
names = {}
label_id = 0

print("📂 Loading dataset...")

# Read all person folders from dataset
for person in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person)

    # Skip if it is not a folder
    if not os.path.isdir(person_path):
        continue

    # Assign a label number to each person
    names[label_id] = person

    # Read all images of that person
    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        # Read image in grayscale
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is not None:
            faces.append(img)      # Store face image
            labels.append(label_id)  # Store corresponding label

    label_id += 1

# Train the face recognition model
recognizer.train(faces, np.array(labels))
print("✅ Model trained successfully")

# Start webcam
cap = cv2.VideoCapture(0)

# Set to store names already marked present
marked = set()

print("📷 Camera started. Press Q to quit.")

# Run camera continuously
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert camera frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the frame
    faces_detected = face_cascade.detectMultiScale(gray, 1.3, 5)

    # Loop through detected faces
    for (x, y, w, h) in faces_detected:
        face_img = gray[y:y+h, x:x+w]

        # Predict the face
        label, confidence = recognizer.predict(face_img)

        # If confidence is good, mark as present
        if confidence < 80:
            name = names[label]
            status = "PRESENT"
            color = (0, 255, 0)

            # Mark attendance only once
            if name not in marked:
                marked.add(name)
                now = datetime.now()

                # Save attendance to CSV file
                df = pd.DataFrame(
                    [[name, status, now.strftime("%H:%M:%S")]],
                    columns=["Name", "Status", "Time"]
                )
                df.to_csv(
                    ATTENDANCE_FILE,
                    mode='a',
                    header=not os.path.exists(ATTENDANCE_FILE),
                    index=False
                )

        # If face is not recognized
        else:
            name = "UNKNOWN"
            status = "ABSENT"
            color = (0, 0, 255)

        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # Display name on screen
        cv2.putText(
            frame,
            name,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    # Show camera window
    cv2.imshow("Face Recognition Attendance", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera and close window
cap.release()
cv2.destroyAllWindows()

print("✅ Attendance session ended")
