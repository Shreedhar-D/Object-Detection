import cv2
import time
import os
from ultralytics import YOLO
from collections import Counter

# Load trained model
model = YOLO(
    r"C:\Users\shree\OneDrive\Desktop\Object-Detection\runs\detect\train\weights\best.pt"
)

CONF_THRESHOLD = 0.6
IOU_THRESHOLD = 0.6

# Class-specific colors (BGR)
colors = {
    "apple": (0, 0, 255),  # Red
    "banana": (0, 255, 255),  # Yellow
    "orange": (0, 165, 255),  # Orange
}

video_path = "test.mp4"

if not os.path.exists(video_path):
    print("Video file not found!")
    exit()

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error opening video.")
    exit()

# Prepare video writer (to save output)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
fps_input = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter("output_video.mp4", fourcc, fps_input, (width, height))

prev_time = 0

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD)

    boxes = results[0].boxes
    class_names = model.names
    counts = Counter()

    for box in boxes:
        conf = float(box.conf)

        if conf < CONF_THRESHOLD:
            continue

        cls_id = int(box.cls)
        label_name = class_names[cls_id]
        counts[label_name] += 1

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = colors.get(label_name, (0, 255, 0))

        # Draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label text
        label_text = f"{label_name} {conf:.2f}"
        cv2.putText(
            frame, label_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )

    # Display counts
    y_offset = 30
    for fruit, count in counts.items():
        text = f"{fruit}: {count}"
        cv2.putText(
            frame, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )
        y_offset += 30

    cv2.imshow("Video Detection", frame)
    out.write(frame)  # Save frame to output file

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("Video processing completed.")
print("Saved output to: output_video.mp4")
