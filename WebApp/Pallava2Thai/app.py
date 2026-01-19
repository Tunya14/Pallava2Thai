from flask import Flask, request, render_template, redirect, url_for, jsonify, send_from_directory
import cv2
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
import os
import uuid
from sklearn.cluster import KMeans
import numpy as np


app = Flask(
    __name__,
    static_folder='static',
    static_url_path='/static'
)
UPLOAD_FOLDER = os.path.join(app.root_path, 'static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
FONT_PATH = os.path.join(app.root_path, 'static', 'fonts', 'THSarabunNew.ttf')

# โหลดโมเดล YOLOv8
model = YOLO('D:/BSCS67T3-34.code/Bot/Model_Training/runs/detect/train/weights/best.pt')

# กลุ่ม label
consonant_labels = {
    'กเต็ม', 'กเต็ม1', 'กเชิง', 'ข', 'ต', 'ถ', 'ท', 'ธ', 'น', 'ป', 'ผ', 'พ', 'ภ', 'ม',
    'ค', 'ยเต็ม', 'ยเชิง', 'รเต็ม', 'รเชิง1', 'รเชิง2', 'ฤ', 'ลเต็ม', 'ลเชิง', 'ว',
    'ศ', 'ษ', 'ส', 'ง', 'ห', 'อ', 'จ', 'ช', 'ญ', 'ฏ', 'ฑ', 'ณ'
}
vowel_labels = {
    'สระเอ', 'เอ', 'สระเอา', 'สระโอ', 'สระโอ1', 'สระไอ', 'สระอา', 'สระอิ', 'สระอิ1',
    'อิ', 'สระอี', 'สระอุ', 'สระอุ1', 'สระอุ2', 'อุ', 'สระอู'
}
tone_labels = {'่', '้', '๊', '๋'}  # สำรองไว้
# ✅ mapping สำหรับสระอิ
label_to_char = {
    #ก
    "กเต็ม": "ก",
    "กเต็ม1": "ก",
    "กเชิง": "ก",
    #ย
    "ยเต็ม": "ย",
    "ยเชิง": "ย",  
    #ร
    "รเต็ม": "ร",
    "รเชิง1": "ร", 
    "รเชิง2": "ร",  
    #ล
    "ลเต็ม": "ล",
    "ลเชิง": "ล",       
    #สระอิ
    "สระอิ": "-ิ",
    "สระอิ1": "-ิ",
    #สระเอ
    "สระเอ": "เ-",
    #สระเอา
    "สระเอา": "เ-า",
    #สระโอ
    "สระโอ": "โ-",
    "สระโอ1": "โ-",
    #สระไอ
    "สระไอ": "ไ-",
    #สระอา
    "สระอา": "-า",
    #สระอี
    "สระอี": "-ี",
    #สระอุ
    "สระอุ": "-ุ",
    "สระอุ1": "-ุ",
    "สระอุ2": "-ุ",
    #สระอู
    "สระอู": "-ู",
}
# ---- ฟังก์ชันแปลงภาพ ----
def to_binary(image_path, output_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    cv2.imwrite(output_path, binary)
    return output_path

def to_contrast(image_path, output_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(img)
    cv2.imwrite(output_path, enhanced)
    return output_path

def to_invert(image_path, output_path):
    img = cv2.imread(image_path)
    invert = cv2.bitwise_not(img)
    cv2.imwrite(output_path, invert)
    return output_path
# ฟังก์ชันปรับภาพ
def remove_white_dots(image_path, output_path=None, min_area=50):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            cv2.drawContours(binary, [cnt], -1, 0, -1)

    if output_path:
        cv2.imwrite(output_path, binary)
    return binary

@app.route('/upload_image', methods=['POST'])
def upload_image():
    file = request.files.get('file')
    if not file or file.filename == '':
        return jsonify({"error": "No file uploaded"}), 400

    try:
        filename = f"{uuid.uuid4().hex}_{file.filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        transform_type = request.form.get('transformType', 'none')
        processed_filename = f"processed_{filename}"
        processed_path = os.path.join(app.config['UPLOAD_FOLDER'], processed_filename)

        if transform_type == 'binary':
            to_binary(filepath, processed_path)
        elif transform_type == 'contrast':
            to_contrast(filepath, processed_path)
        elif transform_type == 'invert':
            to_invert(filepath, processed_path)
        else:
            processed_path = filepath

        min_area = int(request.form.get('min_area', 0))
        if min_area > 0:
            remove_white_dots(processed_path, processed_path, min_area)

        return jsonify({
            "uploaded_image": filename,
            "processed_image": os.path.basename(processed_path)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/', methods=['GET', 'POST'])
def index():
    uploaded_image = None
    processed_image = None
    boxed_image = None
    result_text = ""
    min_area = 0

    if request.method == 'POST':
        file = request.files.get('file')
        if file and file.filename != '':
          try:
                filename = f"{uuid.uuid4().hex}_{file.filename}"
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                uploaded_image = filename
 
                transform_type = request.form.get('transformType', 'none')
                processed_filename = f"processed_{filename}"
                processed_path = os.path.join(app.config['UPLOAD_FOLDER'], processed_filename)
 
                if transform_type == 'binary':
                    to_binary(filepath, processed_path)
                elif transform_type == 'contrast':
                    to_contrast(filepath, processed_path)
                elif transform_type == 'invert':
                    to_invert(filepath, processed_path)
                else:
                    processed_path = filepath

                processed_image = os.path.basename(processed_path)
                min_area = int(request.form.get('min_area', 0))
                if min_area > 0:
                    remove_white_dots(processed_path, processed_path, min_area)
 
                image = Image.open(processed_path).convert("RGB")
                draw = ImageDraw.Draw(image)
                results = model.predict(processed_path, conf=0.3)[0]
                boxes = results.boxes.xyxy.cpu().numpy()
                labels = results.boxes.cls.cpu().numpy()

                try:
                    font = ImageFont.truetype("THSarabunNew.ttf", size=20)
                except:
                    font = ImageFont.load_default()

                letters = []
                for box, label_id in zip(boxes, labels):
                    x1, y1, x2, y2 = box
                    label = model.names.get(int(label_id), "Unknown")
                    color = 'blue' if label in vowel_labels else ('green' if label in tone_labels else ('red' if label in consonant_labels else 'black'))
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                    draw.text((x1, y1-20), label, fill=color, font=font)
                    letters.append({'char': label_to_char.get(label, label), 'x': x1, 'y': y1})

                num_lines = int(request.form.get('num_lines', 3))

                if letters:
                    coords = np.array([[l["y"]] for l in letters])
                    kmeans = KMeans(n_clusters=num_lines, random_state=0).fit(coords)
                    labels_cluster = kmeans.labels_

                    for l, cluster_id in zip(letters, labels_cluster):
                        l["line"] = cluster_id

                    line_order = sorted(range(num_lines), key=lambda c: kmeans.cluster_centers_[c][0])

                    lines = []
                    for line_id in line_order:
                        line_letters = [l for l in letters if l["line"] == line_id]
                        line_letters = sorted(line_letters, key=lambda l: l["x"])
                        lines.append("".join([l["char"] for l in line_letters]))

                    result_text = "\n".join([f"{i+1}. {line}" for i, line in enumerate(lines)])

                    boxed_filename = f"boxed_{uploaded_image}"
                    boxed_filepath = os.path.join(app.config['UPLOAD_FOLDER'], boxed_filename)
                    image.save(boxed_filepath)
                else:
                    lines = []
                    result_text = ""
                    boxed_filename = None

          except Exception as e:
                result_text = f"Error: {str(e)}"
                boxed_image = None
 
    return render_template(
        "index.html",
        uploaded_image=uploaded_image,
        processed_image=processed_image,
        boxed_image=boxed_image,
        result=result_text,
        min_area=min_area
    )

  
@app.route('/update_min_area', methods=['POST'])
def update_min_area():
    uploaded_file = request.form.get('uploaded_file')  # ชื่อไฟล์เดิม
    min_area = int(request.form.get('min_area', 0))
    transform_type = request.form.get('transformType', 'none')

    if not uploaded_file:
        return jsonify({"error": "No file"}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], uploaded_file)
    processed_filename = f"processed_{uploaded_file}"
    processed_path = os.path.join(app.config['UPLOAD_FOLDER'], processed_filename)

    # แปลงภาพ
    if transform_type == 'binary':
        to_binary(filepath, processed_path)
    elif transform_type == 'contrast':
        to_contrast(filepath, processed_path)
    elif transform_type == 'invert':
        to_invert(filepath, processed_path)
    else:
        processed_path = filepath

    if min_area > 0:
        remove_white_dots(processed_path, processed_path, min_area)

    # YOLO detection
    image = Image.open(processed_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    results = model.predict(processed_path, conf=0.3)[0]
    boxes = results.boxes.xyxy.cpu().numpy()
    labels = results.boxes.cls.cpu().numpy()

    try:
        font = ImageFont.truetype("THSarabunNew.ttf", size=20)
    except:
        font = ImageFont.load_default()

    # สร้าง letters
    letters = []
    for box, label_id in zip(boxes, labels):
        x1, y1, x2, y2 = box
        label = model.names.get(int(label_id), "Unknown")
        letters.append({'char': label_to_char.get(label, label), 'x': x1, 'y': y1})
        color = 'blue' if label in vowel_labels else ('green' if label in tone_labels else ('red' if label in consonant_labels else 'black'))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        draw.text((x1, y1-20), label, fill=color, font=font)

    # --- จัดกลุ่มบรรทัดด้วย KMeans ---
    num_lines = int(request.form.get('num_lines', 3))

    if letters:
        coords = np.array([[l["y"]] for l in letters])
        kmeans = KMeans(n_clusters=num_lines, random_state=0).fit(coords)
        labels_cluster = kmeans.labels_

        for l, cluster_id in zip(letters, labels_cluster):
            l["line"] = cluster_id

        line_order = sorted(range(num_lines), key=lambda c: kmeans.cluster_centers_[c][0])

        lines = []
        for line_id in line_order:
            line_letters = [l for l in letters if l["line"] == line_id]
            line_letters = sorted(line_letters, key=lambda l: l["x"])
            lines.append("".join([l["char"] for l in line_letters]))

        result_text = "\n".join([f"{i+1}. {line}" for i, line in enumerate(lines)])

        boxed_filename = f"boxed_{uploaded_file}"
        boxed_filepath = os.path.join(app.config['UPLOAD_FOLDER'], boxed_filename)
        image.save(boxed_filepath)
    else:
        lines = []
        result_text = ""
        boxed_filename = None

    return jsonify({
        "processed_image": processed_filename,
        "boxed_image": boxed_filename,
        "result_text": result_text
    })

@app.route('/yolo_process', methods=['POST'])
def yolo_process():
    uploaded_file = request.form.get('uploaded_file')
    if not uploaded_file:
        return jsonify({"error": "No file uploaded"}), 400
    
    # Path ของไฟล์ต้นฉบับ
    original_path = os.path.join(app.config['UPLOAD_FOLDER'], uploaded_file)
    processed_filename = f"processed_{uploaded_file}"
    processed_path = os.path.join(app.config['UPLOAD_FOLDER'], processed_filename)

    if os.path.exists(processed_path):
        image_path = processed_path
    else:
        image_path = original_path
        
        #return jsonify({"error": "Processed file not found"}), 400

    # YOLO detection
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    results = model.predict(image_path, conf=0.3)[0]
    boxes = results.boxes.xyxy.cpu().numpy()
    labels = results.boxes.cls.cpu().numpy()
 
    letters = []
    for box, label_id in zip(boxes, labels):
        x1, y1, x2, y2 = box
        label = model.names.get(int(label_id), "Unknown")
        text = label_to_char.get(label, label)
 
        box_height = int(y2 - y1)
        font_size = max(20, int(box_height * 0.7))
        try:
            font = ImageFont.truetype(FONT_PATH, size=font_size)
        except:
            font = ImageFont.load_default()

        letters.append({'char': text, 'x': x1, 'y': y1})
        #color = 'blue' if label in vowel_labels else ('green' if label in tone_labels else ('red' if label in consonant_labels else 'black'))
        #draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        #draw.text((x1, y1-20), text, fill=color, font=font)
               # สีกรอบ
        box_color = 'blue' if label in vowel_labels else ('green' if label in tone_labels else ('red' if label in consonant_labels else 'black'))
        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=2)

        # สีตัวอักษร
        text_color = '#39FF14' if label in vowel_labels else ('darkgreen' if label in tone_labels else ('#39FF14' if label in consonant_labels else 'black'))
        draw.text((x1, y1-20), text, fill=text_color, font=font)

    num_lines = int(request.form.get('num_lines', 3))

    if letters:
        coords = np.array([[l["y"]] for l in letters])
        kmeans = KMeans(n_clusters=num_lines, random_state=0).fit(coords)
        labels_cluster = kmeans.labels_

        for l, cluster_id in zip(letters, labels_cluster):
            l["line"] = cluster_id

        line_order = sorted(range(num_lines), key=lambda c: kmeans.cluster_centers_[c][0])

        lines = []
        for line_id in line_order:
            line_letters = [l for l in letters if l["line"] == line_id]
            line_letters = sorted(line_letters, key=lambda l: l["x"])
            lines.append("".join([l["char"] for l in line_letters]))

        result_text = "\n".join([f"{i+1}. {line}" for i, line in enumerate(lines)])

        boxed_filename = f"boxed_{uploaded_file}"
        boxed_filepath = os.path.join(app.config['UPLOAD_FOLDER'], boxed_filename)
        image.save(boxed_filepath)
        # ตรวจสอบว่าไฟล์ถูกสร้างแล้วหรือยัง
    
        
    else:
        lines = []
        result_text = ""
        boxed_filename = None

    return jsonify({
        "processed_image": processed_filename,
        "boxed_image": boxed_filename,
        "result_text": result_text,
        "original_image": uploaded_file
           # สำหรับแสดงภาพต้นฉบับ
       

    })
    

    


if __name__ == '__main__':
    app.run(debug=True)

