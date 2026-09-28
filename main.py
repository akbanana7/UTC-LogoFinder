import numpy as np
import cv2 as cv
from ultralytics import YOLO
import os

import cameraFinder as cF
import modelHandler as mH



try:
    model = YOLO(f"runs/detect/train/weights/best.pt")
except:
    model = mH.trainModel()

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

    # Match the training pipeline: resize with the same interpolation. The
    # detector converts this OpenCV BGR frame to RGB and float32 internally.
    frame = cv.resize(frame, (640, 640))

    results = model(frame, verbose=False)

    # plot is a method; without calling it, imshow receives a method instead of an image array.
    annotatedFrame = results[0].plot()
    for result in results:
        for box in result.boxes:
            print(box.xyxy)
            print(box.conf)

    cv.imshow("frame", annotatedFrame) # Apparently doing ("frame", frame) makes it go into normal color instead of papa smurf
    if cv.waitKey(1) == ord("z"): # Quits if "z" is pressed
        break

# Releases memory and gets rid of all windows
cap.release()
cv.destroyAllWindows()