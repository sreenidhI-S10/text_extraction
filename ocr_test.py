print("Starting OCR...")

from doctr.io import DocumentFile
from doctr.models import ocr_predictor

print("Loading model...")
model = ocr_predictor(pretrained=True)

print("Reading image...")
image = DocumentFile.from_images("img_1b.jpg")

print("Running OCR...")
result = model(image)

print("OCR Result:")
print(result.render())