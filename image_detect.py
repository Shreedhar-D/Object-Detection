import cv2
from ultralytics import YOLO
from collections import Counter
import os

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

# Path to image
image_path = "test.jpg"

# Check if image exists
if not os.path.exists(image_path):
    print("Image not found!")
    exit()

frame = cv2.imread(image_path)

# Run detection
results = model(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD)

boxes = results[0].boxes
class_names = model.names
counts = Counter()

# Draw detections manually
for box in boxes:
    conf = float(box.conf)

    if conf < CONF_THRESHOLD:
        continue

    cls_id = int(box.cls)
    label_name = class_names[cls_id]
    counts[label_name] += 1

    x1, y1, x2, y2 = map(int, box.xyxy[0])
    color = colors.get(label_name, (0, 255, 0))

    # Draw bounding box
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

# Save output image (optional but useful for submission)
output_path = "output_detected.jpg"
cv2.imwrite(output_path, frame)

print("Detection completed.")
print("Counts:", dict(counts))
print("Saved output to:", output_path)

cv2.imshow("Image Detection", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
