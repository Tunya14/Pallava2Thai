from ultralytics import YOLO


if __name__ == '__main__':
    # Load the YOLOv8 model
    model = YOLO("yolov8n.pt")  

    # Train the model using GPU
    model.train(data="C:/Users/ACER/Documents/Project_end/data.yaml", 
                epochs=100, 
                imgsz=640, 
                batch=8, lr0=0.001, 
                weight_decay=0.0005, 
                val=True, patience=20,  
                device="cuda:0", 
                augment=False, 
                workers=0 )
    
