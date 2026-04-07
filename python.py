from ultralytics import YOLO

# Load the standard YOLOv8n model you are using for lanes
lane_model = YOLO("yolov8n.pt")

# Export it to ONNX (matching the settings of your spot model)
lane_model.export(format="onnx", imgsz=640, half=True)