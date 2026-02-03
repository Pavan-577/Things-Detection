import cv2
from ultralytics import YOLO
import time
import csv
from datetime import datetime

# Load YOLOv8 pretrained model (COCO dataset - 80 classes)
model = YOLO("yolov8n.pt")

# ✅ Add custom class names (placeholders, not real detection!)
custom_classes = ["id card", "pen", "earbuds", "charger"]
model.names.update({len(model.names) + i: name for i, name in enumerate(custom_classes)})

# Open webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

prev_time = 0

# Create CSV file for detections
csv_file = open("detections.csv", mode="w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["Timestamp", "Object", "Confidence", "X1", "Y1", "X2", "Y2"])

while True:
    ret, frame = cap.read()
    # Run YOLO detection
    results = model(frame, conf=0.35)

    # Annotate frame
    annotated_frame = results[0].plot()

    # Calculate FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    prev_time = curr_time
    cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Save detections to CSV
    for box in results[0].boxes:
        cls_id = int(box.cls[0])              
        label = model.names.get(cls_id, "Unknown")  
        conf = float(box.conf[0])             
        x1, y1, x2, y2 = map(int, box.xyxy[0])  

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        csv_writer.writerow([timestamp, label, f"{conf:.2f}", x1, y1, x2, y2])

    # Show frame
    cv2.imshow("YOLOv8 Live Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
csv_file.close()
cv2.destroyAllWindows()
