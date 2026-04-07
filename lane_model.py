from ultralytics import YOLO
model = YOLO("yolov8n.pt")  # You can also use yolov8s.pt, m.pt, etc.
model.train(data="C:/Users/HP/Pictures/densitometer/data.yaml", epochs=30, imgsz=640)


