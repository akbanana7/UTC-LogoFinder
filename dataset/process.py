from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
from ultralytics import YOLO
import os

inputDir = Path("images/main") # Change this path to choose where it gets the pictures from
outputDir = Path("images/train") # Change this path to choose the output directory (for images). -- CHANGE BETWEEN "train" AND "output" TO SUIT NEEDS
labelDir = Path("images/finish")  # Change this path to choose the label directory.

outputDir.mkdir(exist_ok=True)
labelDir.mkdir(parents=True, exist_ok=True)



# Init
for path in outputDir.iterdir():
    if path.is_file():
        path.unlink()

for path in labelDir.iterdir():
    if path.is_file():
        path.unlink()

# Edit this string to set the contents of labels.txt.
labelsText = "Edit this string"
(labelDir / "labels.txt").write_text("UTC")

# Start
for imagePath in inputDir.glob("*.jpg"):
    with Image.open(imagePath) as img:
        processed = ImageOps.pad(
            img,
            (640, 640),
            method=Image.Resampling.LANCZOS,
            color=(114, 114, 114),
        )
        processed.save(outputDir / imagePath.name, quality=95)


for index, imagePath in enumerate(outputDir.glob("*.jpg"), start=1):
    imagePath.rename(outputDir / f"{index}.jpg")

model = YOLO("../runs/detect/train/weights/best.pt")

for index, imagePath in enumerate(outputDir.glob("*.jpg"), start=1):
    with Image.open(imagePath) as img:
        image = np.asarray(img.convert("RGB"))
    results = model(image, verbose=False)
    height, width = image.shape[:2]
    labels = []
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x_center = ((x1 + x2) / 2) / width
            y_center = ((y1 + y2) / 2) / height
            box_width = (x2 - x1) / width
            box_height = (y2 - y1) / height
            class_id = int(box.cls[0].item())
            labels.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"
            )

    (labelDir / f"{imagePath.stem}.txt").write_text("\n".join(labels))