print("Starting OCR...")

from doctr.io import DocumentFile
from doctr.models import ocr_predictor
import cv2
import numpy as np

# -------------------------------
# 1) PREPROCESS FUNCTION
# -------------------------------
def preprocess_image(input_path="img_2b.jpg", output_path="processed_for_ocr.png"):

    print("🔧 Preprocessing image...")

    # Read image
    img = cv2.imread(input_path)
    if img is None:
        raise FileNotFoundError(f"❌ Input image not found: {input_path}")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Remove noise
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)

    # Increase contrast
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # Adaptive threshold (black/white)
    # 5️⃣ Adaptive thresholding (invert: text white, background black)
    binary = cv2.adaptiveThreshold(
    enhanced, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,   # <-- made text white, background black
    31, 2
    )


    # Resize (better OCR)
    h, w = binary.shape
    scaled = cv2.resize(binary, (w * 2, h * 2))

    # Save processed image
    cv2.imwrite(output_path, scaled)
    print(f"✅ Preprocessing done — saved as: {output_path}")

    return output_path


# -------------------------------
# 2) OCR FUNCTION
# -------------------------------
def text_extraction(image_path):

    print("⚡ Loading OCR model...")
    model = ocr_predictor(pretrained=True)

    print(f"📖 Reading image: {image_path}")
    image = DocumentFile.from_images(image_path)

    print("🔍 Running OCR...")
    result = model(image)

    print("\n===== 📝 OCR Result =====")
    print(result.render())
    print("===========================")


# -------------------------------
# 3) WORKFLOW (AUTOMATIC)
# -------------------------------
processed_path = preprocess_image("img_2b.jpg")   # step 1
text_extraction(processed_path)                   # step 2
