from ultralytics import YOLO

# โหลดโมเดลที่เทรนไว้ (เช่น best.pt)
model = YOLO("C:/Users/ACER/Documents/Project_end/runs/detect/train/weights/best.pt")

# ทำการทำนายภาพหรือโฟลเดอร์ภาพ ด้วย confidence ≥ 70%
results = model.predict(
    source="C:/Users/ACER/Documents/Project_end/train/images/24gray.jpg",  # สามารถเป็น path ไปยังภาพเดี่ยว, โฟลเดอร์, วิดีโอ ฯลฯ
                         # ตั้ง confidence threshold ที่ 70%
    save=True,                    # บันทึกผลลัพธ์พร้อม bounding box
    save_txt=True,                # บันทึกผลเป็นไฟล์ .txt (เหมือน YOLO format)
    imgsz=640                     # ขนาดภาพสำหรับ predict (ควรเท่ากับตอน train)
)

