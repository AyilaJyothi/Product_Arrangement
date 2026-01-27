import numpy as np

def group_rows(boxes, threshold=40):
    rows = []
    for box in sorted(boxes, key=lambda x: x[1]):
        placed = False
        for row in rows:
            if abs(row[0][1] - box[1]) < threshold:
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])
    return rows


def check_spacing(row, tolerance=50):
    centers = [(b[0]+b[2])//2 for b in row]
    centers.sort()
    gaps = [centers[i+1]-centers[i] for i in range(len(centers)-1)]
    if len(gaps) < 2:
        return True
    return max(gaps) - min(gaps) < tolerance


def check_arrangement(boxes):
    rows = group_rows(boxes)
    issues = []

    for i, row in enumerate(rows):
        row = sorted(row, key=lambda x: x[0])

        y_values = [b[1] for b in row]
        if max(y_values) - min(y_values) > 30:
            issues.append(f"Row {i+1} misaligned")

        if not check_spacing(row):
            issues.append(f"Row {i+1} uneven spacing")

        if len(row) < 3:
            issues.append(f"Row {i+1} missing products")

    if issues:
        return "INCORRECT", issues

    return "CORRECT", ["Shelf is well arranged"]
