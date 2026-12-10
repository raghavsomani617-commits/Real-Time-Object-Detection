
import cv2
import time
from collections import Counter
from ultralytics import YOLO

print("Loading YOLO model...")
model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Webcam not accessible.")
    exit()

print("Live Object Detection Started!")
print("Press Q to quit.")

prev_time = time.time()

while True:
    success, frame = cap.read()

    if not success:
        print("Unable to read webcam frame.")
        break

    results = model.predict(frame, conf=0.40, verbose=False)
    annotated_frame = results[0].plot()

    # Object counting
    class_ids = results[0].boxes.cls.tolist()
    object_names = [model.names[int(i)] for i in class_ids]
    object_counts = Counter(object_names)

    total_objects = len(object_names)

    # FPS calculation
    current_time = time.time()
    fps = 1 / max(current_time - prev_time, 0.001)
    prev_time = current_time

    # Total objects
    cv2.putText(
        annotated_frame,
        f"Total Objects: {total_objects}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # FPS display
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Category-wise count
    y_position = 110

    for name, count in object_counts.items():
        cv2.putText(
            annotated_frame,
            f"{name}: {count}",
            (20, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )
        y_position += 30

    cv2.imshow("Real-Time Object Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Detection stopped successfully.")
