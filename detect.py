import cv2
import time
from ultralytics import YOLO
from collections import Counter

# Load trained model
model = YOLO(
    r"C:\Users\shree\OneDrive\Desktop\Object-Detection\runs\detect\train\weights\best.pt"
)

# Confidence threshold (adjust if needed)
CONF_THRESHOLD = 0.6
IOU_THRESHOLD = 0.6

# Class-specific colors (BGR format)
colors = {
    "apple": (0, 0, 255),  # Red
    "banana": (0, 255, 255),  # Yellow
    "orange": (0, 165, 255),  # Orange
}

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

print("Press 'q' to quit")

prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection with stronger thresholds
    results = model(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD)

    boxes = results[0].boxes
    class_names = model.names

    counts = Counter()

    # Draw manually for better control
    for box in boxes:
        conf = float(box.conf)

        # Extra safety filter
        if conf < CONF_THRESHOLD:
            continue

        cls_id = int(box.cls)
        label = class_names[cls_id]
        counts[label] += 1

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        color = colors.get(label, (0, 255, 0))

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label with confidence
        text = f"{label} {conf:.2f}"
        cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Display object counts
    y_offset = 30
    for fruit, count in counts.items():
        count_text = f"{fruit}: {count}"
        cv2.putText(
            frame,
            count_text,
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        y_offset += 30

    cv2.imshow("Fruit Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
