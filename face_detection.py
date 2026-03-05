import cv2
import time
import math

def log_event(message):
    with open("cheating_log.txt", "a") as file:
        file.write(f"{time.strftime('%H:%M:%S')} - {message}\n")

# Load face detection model
face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

face_missing_start = None
prev_center = None
movement_count = 0

while True:
    suspicion_score = 0  # Reset every frame

    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    # Draw face boxes
    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame, (x, y), (x + w, y + h),
            (0, 255, 0), 2
        )

    # MULTIPLE FACE WARNING
    if len(faces) > 1:
        suspicion_score += 3
        log_event("Multiple faces detected")

        cv2.putText(
            frame,
            "WARNING: Multiple faces detected!",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2
        )

    # FACE MISSING LOGIC
    if len(faces) == 0:
        if face_missing_start is None:
            face_missing_start = time.time()
        elif time.time() - face_missing_start > 3:
            suspicion_score += 2
            log_event("Face not visible")

            cv2.putText(
                frame,
                "WARNING: Face not visible!",
                (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2
            )
    else:
        face_missing_start = None

        # HEAD MOVEMENT LOGIC
        (x, y, w, h) = faces[0]
        center = (x + w // 2, y + h // 2)

        if prev_center is not None:
            dist = math.dist(center, prev_center)
            if dist > 25:
                movement_count += 1

        prev_center = center

        if movement_count > 15:
            suspicion_score += 1
            log_event("Excessive head movement")

            cv2.putText(
                frame,
                "WARNING: Excessive head movement!",
                (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2
            )

    # Display info
    cv2.putText(
        frame,
        f"Faces detected: {len(faces)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2.putText(
        frame,
        f"Suspicion Score: {suspicion_score}",
        (10, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 255),
        2
    )

    cv2.imshow("Smart Cheating Detection - Press Q to Exit", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
