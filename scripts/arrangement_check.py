from ultralytics import YOLO
import numpy as np
import os
import cv2

model = YOLO("models/best.pt")

test_folder = "data/Testing/"
output_folder = "results/misplacement_outputs/"
os.makedirs(output_folder, exist_ok=True)

image_list = os.listdir(test_folder)

for img_name in image_list:
    image_path = os.path.join(test_folder, img_name)
    print(f"\nProcessing: {img_name}")

    results = model(image_path)
    img = cv2.imread(image_path)

    for result in results:
        boxes = result.boxes
        names = result.names  # actual class names from your trained model

        # Step 1: Store product positions dynamically
        product_positions = []
        for box in boxes:
            cls_id = int(box.cls)
            label = names[cls_id]  # Use actual label from YOLO
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x_center = int((x1 + x2) / 2)
            y_center = int((y1 + y2) / 2)

            product_positions.append({
                "label": label,
                "x_center": x_center,
                "y_center": y_center,
                "bbox": (x1, y1, x2, y2)
            })

        # Step 2: Group products by row (y coordinate)
        rows = {}
        for p in product_positions:
            y = p["y_center"]
            row_found = False
            for row_y in rows:
                if abs(row_y - y) <= 40:
                    rows[row_y].append(p)
                    row_found = True
                    break
            if not row_found:
                rows[y] = [p]

        # Step 3: Misplacement check
        print("---- MISPLACEMENT REPORT ----")
        for row_y, row_products in rows.items():
            row_products.sort(key=lambda x: x["x_center"])
            last_label = None
            for p in row_products:
                if last_label is None:
                    last_label = p["label"]
                    continue

                if p["label"] != last_label:
                    labels_in_row = [pr["label"] for pr in row_products]
                    last_label_index = labels_in_row.index(last_label)
                    if last_label in labels_in_row[last_label_index+1:]:
                        print(f"❌ MISPLACED: {p['label']} at x={p['x_center']} in row y={row_y}")
                        cx, cy = p["x_center"], p["y_center"]
                        cv2.circle(img, (cx, cy), 30, (0, 0, 255), 3)
                    else:
                        print(f"✅ OK: {p['label']}")
                    last_label = p["label"]
                else:
                    print(f"✅ OK: {p['label']}")

    # Save result image
    save_path = os.path.join(output_folder, img_name)
    cv2.imwrite(save_path, img)
    print(f"Saved Output → {save_path}")
