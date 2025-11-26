import re
from doctr.io import DocumentFile
from doctr.models import ocr_predictor

print("🔍 Running OCR... Please wait...")

# ----- LOAD IMAGE -----
image = DocumentFile.from_images("img2.jpg")   # change file name if needed

# ----- LOAD MODEL -----
model = ocr_predictor(pretrained=True)

# ----- RUN OCR -----
result = model(image)
text = result.render()

# ----- CLEAN TEXT -----
text = text.replace("₹ ", "₹").replace("\n", "\n").strip()

# Print raw OCR text (optional debug)
# print("\n----- OCR TEXT -----\n", text)

# Split into lines for structured extraction
lines = [l.strip() for l in text.split("\n") if l.strip()]

# ----- SMART SEARCH FUNCTION -----
def find_value(keywords, patterns):
    for line in lines:
        if any(k.lower() in line.lower() for k in keywords):
            for p in patterns:
                m = re.search(p, line, re.IGNORECASE)
                if m:
                    return m.group(1).strip()
    return "Not Found"


# ----- FIELD EXTRACTION -----

# ✅ MRP (supports ₹, Rs., :, /-, decimals)
mrp = find_value(
    ["mrp", "maximum retail price"],
    [
        r"₹\s*([0-9]+\.?[0-9]*)",
        r"rs\.?\s*([0-9]+\.?[0-9]*)",
        r":\s*([0-9]+\.?[0-9]*)",
        r"([0-9]+\.?[0-9]*)\s*/-"
    ]
)

# ✅ Net Weight (g, kg, ml, L)
net_weight = find_value(
    ["net weight", "wt"],
    [r"([0-9]+\.?[0-9]*\s*(g|kg|ml|l))"]
)

# ✅ MFG / Manufactured Date (DD/MM/YYYY, MM-YYYY, Month Year)
mfg_date = find_value(
    ["mfg", "manufactured", "packed on"],
    [
        r"(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})",
        r"([A-Za-z]+\s*\d{4})"
    ]
)

# ✅ Batch Number
batch_no = find_value(
    ["batch"],
    [r"batch.*?\s([a-zA-Z0-9\-\/]+)"]
)

# ✅ Best Before (duration or date)
best_before = find_value(
    ["best before"],
    [r"best before\s*([a-zA-Z0-9\s\/\-]+)"]
)

# ✅ Manufacturing State / City (before pincode)
state = find_value(
    ["manufactured", "address", "dist", "city"],
    [r",\s*([A-Za-z\s]+)\s*-\s*\d{6}"]
)


# ----- PRINT OUTPUT -----
print("\n✅ ------ EXTRACTED PRODUCT INFO ------")
print("MRP:", mrp)
print("Net Weight:", net_weight)
print("MFG Date:", mfg_date)
print("Batch No.:", batch_no)
print("Best Before:", best_before)
print("State/Location:", state)
print("✅ -----------------------------------")
