import numpy as np
import cv2 as cv
from ultralytics import YOLO
import openvino as ov
import os

import cameraFinder as cF
import modelHandler as mH


if __name__ == "__main__":
    try:
        model = YOLO(f"./runs/detect/train/weights/best.pt")
    except:
        model = mH.trainModel()

    # Export and use openVino model for better performance on intel

    model.export(
        format="openvino",
        imgsz=640,
        half=True
    )

    model = YOLO("./runs/detect/train/weights/best_openvino_model/")

    print(cF.findCamera()) # List camera indexes

    camIndex = int(input("Enter camera index: "))
    if type(camIndex) != int:
        raise TypeError("Camera index is not of type Integer")

    cap = cv.VideoCapture(camIndex) # Opens the camera at entered index
    if not cap.isOpened(): # Checks if you can actually open the camera
        print("Cannot open camera object")
        raise TypeError("Camera object cannot open")

    print("--Z to exit--")
    while True:
        ret, frame = cap.read()

        if not ret: # Checks for frames
            print("Cannot find new frame. Camera disconnect?")
            break

        #frame = cv.resize(frame, (640, 640))

        results = model(frame, verbose=False, device="xpu")

        annotatedFrame = frame.copy()
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                confidence = float(box.conf[0])
                labelId = int(box.cls[0])
                labelText = result.names.get(labelId, str(labelId))
                if labelId == 0:
                    labelText = "UTC"

                color = (0, 255, 0) if confidence > 0.7 else (0, 0, 255)
                cv.rectangle(annotatedFrame, (x1, y1), (x2, y2), color, 2)

                text = f"{labelText} {confidence:.2f}"
                cv.putText(annotatedFrame, text, (x1, max(y1 - 10, 15)),
                           cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                print(box.xyxy)
                print(box.conf)

        cv.imshow("Camera Display", annotatedFrame) 
        if cv.waitKey(1) == ord("z"): # Quits if "z" is pressed
            break

    # Releases memory and gets rid of all windows
    cap.release()
    cv.destroyAllWindows()