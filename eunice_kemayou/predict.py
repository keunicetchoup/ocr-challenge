"""OCR submission using doctr + symspellpy post-correction.

Detection: db_mobilenet_v3_large (fast)
Recognition: crnn_vgg16_bn (CTC-based, single forward pass)
Post-processing: CLAHE preprocessing, watermark filter, spell correction
"""

import re
import cv2
import numpy as np
from PIL import Image


def _preprocess(image: Image.Image) -> np.ndarray:
    img = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def _spell_correct(text, sym):
    words = text.split()
    corrected = []
    for w in words:
        clean = re.sub(r"[^a-zA-Z]", "", w)
        if len(clean) < 3 or w.isdigit():
            corrected.append(w)
            continue
        if clean.isupper() and len(clean) <= 5:
            corrected.append(w)
            continue
        suggestions = sym.lookup(clean.lower(), max_edit_distance=2, verbosity=0)
        if suggestions and suggestions[0].distance > 0:
            corrected.append(suggestions[0].term)
        else:
            corrected.append(w)
    return " ".join(corrected)


def load_model() -> object:
    from doctr.models import ocr_predictor
    from symspellpy import SymSpell
    import importlib.resources

    ocr = ocr_predictor(
        det_arch="db_mobilenet_v3_large",
        reco_arch="crnn_vgg16_bn",
        pretrained=True,
        assume_straight_pages=True,
    )

    sym = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
    dict_path = str(
        importlib.resources.files("symspellpy").joinpath(
            "frequency_dictionary_en_82_765.txt"
        )
    )
    sym.load_dictionary(dict_path, term_index=0, count_index=1)

    return (ocr, sym)


def predict(model: object, image: Image.Image) -> str:
    ocr, sym = model
    img = _preprocess(image)
    result = ocr([img])
    text = result.render()

    skip = ["camscanner", "scanned with"]
    lines = text.strip().split("\n")
    filtered = [
        l
        for l in lines
        if l.strip() and not any(s in l.strip().lower() for s in skip)
    ]
    cleaned = "\n".join(filtered)

    return _spell_correct(cleaned, sym)


if __name__ == "__main__":
    import sys

    m = load_model()
    img = Image.open(sys.argv[1]).convert("RGB")
    print(predict(m, img))
