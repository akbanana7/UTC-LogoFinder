from ultralytics import YOLO # Imports YOLO model thing. Easy image recognition
import torch
import intel_extension_for_pytorch as ipex 
device = "xpu" # Either "cpu" or "xpu"
print(f"Using {device}")

def trainModel():

    model = YOLO("yolo26n.pt")
    model.train(
        data="data.yaml",
        epochs=80,
        imgsz=640,
        batch=8,
        device=device,
        workers=0
    )
    return model