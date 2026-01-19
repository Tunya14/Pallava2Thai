import cv2
import numpy as np

def preprocess_for_ocr(image_path, output_path=None):
    # 1. Read image
    img = cv2.imread(image_path)

    # 2. Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. Noise removal (Gaussian Blur)
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)

    # 4. Adaptive Thresholding (better than global for varied lighting)
    binary = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 35, 11
    )

    # 5. Morphological operations to clean text regions
    kernel = np.ones((2, 2), np.uint8)
    morph = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # 6. (Optional) Resize to improve OCR accuracy
    scale_percent = 150
    width = int(morph.shape[1] * scale_percent / 100)
    height = int(morph.shape[0] * scale_percent / 100)
    resized = cv2.resize(morph, (width, height), interpolation=cv2.INTER_LINEAR)

    # Save processed image if needed
    if output_path:
        cv2.imwrite(output_path, resized)

    return resized

# Load as grayscale
# img = cv2.imread("C:/Users/ACER/Desktop/Project/dataset/dataset/dataset_yolo/images/train/1-1_rot0.jpg", cv2.IMREAD_GRAYSCALE)


processed = preprocess_for_ocr("C:/Users/ACER/Desktop/Project/dataset/dataset/dataset_yolo/images/train/p7_rot0.jpg", "C:/Users/ACER/Desktop/Project/dataset/dataset/dataset_yolo/images/train/processed2.png")
# cv2.imshow("Processed for OCR", processed)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

# Save result
# cv2.imwrite("C:/Users/ACER/Desktop/Project/dataset/dataset/dataset_yolo/images/train/1-10_rot0.jpg.jpg", binary)
