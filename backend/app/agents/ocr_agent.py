"""
OCR Agent with image preprocessing and medical spellcheck.
"""

import os
import uuid
import re
from pathlib import Path

import easyocr
import fitz
import cv2
import numpy as np

reader = easyocr.Reader(['en'])

MEDICAL_TERMS = {
    "hypertension", "diabetes", "cholesterol", "medication", "prescription",
    "diagnosis", "symptoms", "treatment", "patient", "hospital", "clinical",
    "laboratory", "hemoglobin", "glucose", "creatinine", "potassium", "sodium",
    "calcium", "magnesium", "platelet", "leukocyte", "erythrocyte", "hematocrit",
    "thyroid", "hepatic", "renal", "cardiac", "pulmonary", "neurological",
    "gastrointestinal", "musculoskeletal", "dermatological", "ophthalmic",
    "otolaryngology", "psychiatric", "oncology", "radiology", "pathology",
    "immunology", "epidemiology", "pharmacology", "therapeutic", "prognosis",
    "benign", "malignant", "acute", "chronic", "idiopathic", "iatrogenic",
    "comorbidity", "contraindication", "efficacy", "toxicity", "metastasis",
    "ischemia", "infarction", "hemorrhage", "thrombosis", "embolism", "aneurysm",
    "stenosis", "cirrhosis", "fibrosis", "necrosis", "atrophy", "hypertrophy",
    "dysplasia", "neoplasm", "carcinoma", "sarcoma", "lymphoma", "leukemia",
    "myocardial", "pericardial", "endocardial", "arrhythmia", "tachycardia",
    "bradycardia", "fibrillation", "palpitation", "syncope", "dyspnea",
    "orthopnea", "paroxysmal", "edema", "cyanosis", "jaundice", "pallor",
    "erythema", "petechiae", "ecchymosis", "purpura", "urticaria", "vesicle",
    "pustule", "macule", "papule", "plaque", "nodule", "tumor", "cyst",
    "abscess", "fistula", "ulcer", "erosion", "fissure", "scar", "striae",
}


def _preprocess_image(image_array: np.ndarray) -> np.ndarray:
    """Preprocess image for better OCR accuracy."""
    try:
        if len(image_array.shape) == 3:
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_array

        denoised = cv2.bilateralFilter(gray, 9, 75, 75)

        binary = cv2.adaptiveThreshold(
            denoised, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31, 2
        )

        coords = np.column_stack(np.where(binary > 0))
        if len(coords) > 0:
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = 90 + angle
            if abs(angle) > 0.5:
                h, w = binary.shape
                center = (w // 2, h // 2)
                matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                binary = cv2.warpAffine(
                    binary, matrix, (w, h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE
                )

        sharpen_kernel = np.array([[-1, -1, -1],
                                   [-1,  9, -1],
                                   [-1, -1, -1]])
        sharpened = cv2.filter2D(binary, -1, sharpen_kernel)
        return sharpened

    except Exception:
        return image_array


def _medical_spellcheck(text: str) -> str:
    """Apply medical spellcheck to OCR text."""
    if not text:
        return text

    corrections = {
        r'\b([A-Z][a-z]+)rn\b': r'\1rn',
        r'\bdi abetes\b': 'diabetes',
        r'\bdi abetic\b': 'diabetic',
        r'\bhyper tens ion\b': 'hypertension',
        r'\bhyper tension\b': 'hypertension',
        r'\bcho lesterol\b': 'cholesterol',
        r'\bmed ication\b': 'medication',
        r'\bmedica tion\b': 'medication',
        r'\bprescri ption\b': 'prescription',
        r'\bdi agnosis\b': 'diagnosis',
        r'\bsym ptoms\b': 'symptoms',
        r'\btreat ment\b': 'treatment',
        r'\bpat ient\b': 'patient',
        r'\bhosp ital\b': 'hospital',
        r'\bcli nical\b': 'clinical',
        r'\blab oratory\b': 'laboratory',
        r'\bhemo globin\b': 'hemoglobin',
        r'\bglu cose\b': 'glucose',
        r'\bcrea tinine\b': 'creatinine',
        r'\bthyr oid\b': 'thyroid',
        r'\bhep atic\b': 'hepatic',
        r'\bren al\b': 'renal',
        r'\bcard iac\b': 'cardiac',
        r'\bpul monary\b': 'pulmonary',
        r'\bneur ological\b': 'neurological',
        r'(\d+)mg': r'\1 mg',
        r'(\d+)mcg': r'\1 mcg',
        r'(\d+)ml': r'\1 mL',
        r'(\d+)mg/dl': r'\1 mg/dL',
        r'\b0\b': 'O',
        r'\bl\b': '1',
    }

    corrected = text
    for pattern, replacement in corrections.items():
        corrected = re.sub(pattern, replacement, corrected, flags=re.IGNORECASE)

    return corrected


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text from PDF with preprocessing and spellcheck.

    Args:
        pdf_path: Path to PDF

    Returns:
        Extracted text
    """
    if not os.path.exists(pdf_path):
        return ""

    try:
        doc = fitz.open(pdf_path)
        full_text = ""
        temp_dir = Path("temp_images")
        temp_dir.mkdir(exist_ok=True)

        for page_num, page in enumerate(doc):
            direct_text = page.get_text("text")

            if direct_text and len(direct_text.strip()) > 30:
                full_text += "\n" + direct_text.strip() + "\n"
                continue

            pix = page.get_pixmap(matrix=fitz.Matrix(4, 4))
            unique_id = uuid.uuid4().hex
            image_path = temp_dir / f"page_{page_num}_{unique_id}.png"
            pix.save(str(image_path))

            try:
                img_array = cv2.imread(str(image_path))
                if img_array is not None:
                    img_array_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
                    processed = _preprocess_image(img_array_rgb)
                    preprocessed_path = temp_dir / f"preproc_{page_num}_{unique_id}.png"
                    cv2.imwrite(str(preprocessed_path), processed)
                    result = reader.readtext(str(preprocessed_path), detail=0, paragraph=True)
                    try:
                        preprocessed_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                else:
                    result = reader.readtext(str(image_path), detail=0, paragraph=True)
            except Exception:
                result = reader.readtext(str(image_path), detail=0, paragraph=True)

            page_text = "\n".join(result)
            page_text = _medical_spellcheck(page_text)
            full_text += "\n" + page_text + "\n"

            try:
                image_path.unlink(missing_ok=True)
            except Exception:
                pass

        doc.close()
        return full_text.strip()

    except Exception:
        return ""