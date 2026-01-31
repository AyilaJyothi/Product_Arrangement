from ultralytics import YOLO
import cv2
from scripts.arrangement_check import check_arrangement

model = YOLO("models/best.pt")

image_path = "test_images/shelf.jpg"
results = model(image_path)

img = cv2.imread(image_path)

boxes = []
for r in results:
    for b in r.boxes.xyxy:
        x1, y1, x2, y2 = map(int, b)
        boxes.append((x1, y1, x2, y2))

status, messages, wrong_boxes = check_arrangement(boxes)

for x1, y1, x2, y2 in boxes:
    if (x1, y1, x2, y2) in wrong_boxes:
        # 🔴 RED CIRCLE on wrong product
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        radius = max((x2 - x1), (y2 - y1)) // 2
        cv2.circle(img, (cx, cy), radius, (0, 0, 255), 3)
    else:
        # 🟢 GREEN box for correct products
        cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)

color = (0,255,0) if status == "CORRECT" else (0,0,255)
cv2.putText(img, status, (30,40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

print("\nRESULT:", status)
for m in messages:
    print("-", m)

cv2.imshow("SmartStock AI Arrangement Result", img)
cv2.waitKey(0)
