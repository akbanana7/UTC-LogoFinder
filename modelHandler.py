from ultralytics import YOLO # Imports YOLO model thing. Easy image recognition



def trainModel():
    model = YOLO("yolo26n.pt")
    model.train(
        data="data.yaml",
        epochs=75,
        imgsz=640,
        batch=8
    )
    return model