import base64
import easyocr
from PIL import Image, ImageEnhance, ImageFilter
import io
import numpy as np

# Initialize EasyOCR reader once
reader = easyocr.Reader(['en'], gpu=False)

def extract_plate_from_base64(b64_string: str) -> str:
    """
    Decodes a base64 image, preprocesses it using PIL only (no cv2),
    and extracts text using EasyOCR.
    """
    try:
        # 1. Decode base64 image
        if ',' in b64_string:
            b64_string = b64_string.split(',')[1]

        img_data = base64.b64decode(b64_string)
        img_pil = Image.open(io.BytesIO(img_data)).convert('RGB')

        # 2. Image Processing using PIL only
        # Convert to grayscale
        gray = img_pil.convert('L')

        # Sharpen to make text edges crisper
        sharpened = gray.filter(ImageFilter.SHARPEN)

        # Boost contrast so text stands out from background
        enhancer = ImageEnhance.Contrast(sharpened)
        enhanced = enhancer.enhance(2.0)

        # Convert to numpy array for EasyOCR
        img_array = np.array(enhanced)

        # 3. Text Extraction with EasyOCR
        result = reader.readtext(
            img_array,
            allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ',
            width_ths=0.7,
            contrast_ths=0.1,
            detail=1
        )

        plate_text = ""
        boxes = []
        for res in result:
            bbox = res[0]
            text = res[1]
            confidence = res[2]
            # Accept low threshold since hand-drawn text scores lower
            if confidence > 0.15:
                clean_text = ''.join(e for e in text if e.isalnum()).upper()
                plate_text += clean_text
                # Convert numpy float/int to python float for JSON serialization
                boxes.append([[float(pt[0]), float(pt[1])] for pt in bbox])

        print(f"OCR result: '{plate_text}' from {len(result)} detections")
        return {"plate": plate_text, "boxes": boxes}

    except Exception as e:
        print(f"OCR Error: {e}")
        return {"plate": "", "boxes": []}

