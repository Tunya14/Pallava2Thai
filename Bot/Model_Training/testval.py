from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("C:/Users/ACER/Documents/Project_end/runs/detect/train/weights/best.pt")
    results = model.val(data="C:/Users/ACER/Documents/Project_end/data.yaml", split="test")

    print("Precision:", results.metrics.precision)
    print("Recall:", results.metrics.recall)
    print("mAP@0.5:", results.metrics.map50)
    print("mAP@0.5:0.95:", results.metrics.map50_95)