# For de-identifying text and loading/splitting text and images.

import pydicom
import cv2
import numpy as np
from PIL import Image
import pytesseract

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

# For de-identifying text
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine

# Initialize Presidio components
analyzer = AnalyzerEngine()
anonymizer = AnonymizerEngine()

# ----------------- Text De-identification ----------------- #

def deidentify_text(text: str) -> str:
    """Uses Presidio to find and remove PHI from text."""
    analyzer_results = analyzer.analyze(text=text, language='en')
    anonymized_result = anonymizer.anonymize(
        text=text,
        analyzer_results=analyzer_results
    )
    return anonymized_result.text

def load_and_split_text(file_path: str = None, is_transcribed_text: bool = False, text_content: str = None):
    """Loads, de-identifies, and splits a text file or transcribed text."""
    from langchain_core.documents import Document

    if text_content:
        content = text_content
    elif file_path:
        loader = TextLoader(file_path)
        docs = loader.load()
        content = docs[0].page_content
    else:
        raise ValueError("Either file_path or text_content must be provided.")

    deidentified_content = deidentify_text(content)
    documents = [Document(page_content=deidentified_content)]

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return splitter.split_documents(documents)

# ----------------- Image De-identification ----------------- #

def anonymize_dicom_metadata(dicom_file: pydicom.Dataset) -> pydicom.Dataset:
    """Anonymizes DICOM metadata fields containing PHI."""
    sensitive_tags = [
        (0x0010, 0x0010),  # PatientName
        (0x0010, 0x0020),  # PatientID
        (0x0010, 0x0030),  # PatientBirthDate
        (0x0010, 0x0040),  # PatientSex
        (0x0008, 0x0090),  # ReferringPhysicianName
        (0x0008, 0x0050),  # AccessionNumber
        (0x0008, 0x0080),  # InstitutionName
    ]
    for tag in sensitive_tags:
        if tag in dicom_file:
            dicom_file[tag].value = "ANONYMIZED"
    return dicom_file

def remove_text_from_image(image_array: np.ndarray) -> np.ndarray:
    """Detects and masks visible text (burned-in PHI) in an image using OCR."""
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY) if len(image_array.shape) == 3 else image_array
    data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)

    for i, text in enumerate(data['text']):
        if int(data['conf'][i]) > 60 and text.strip():
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            # Mask the text region with a blur
            image_array[y:y+h, x:x+w] = cv2.blur(image_array[y:y+h, x:x+w], (15, 15))
    return image_array

def load_and_preprocess_image(file_path: str) -> Image.Image:
    """Loads a DICOM or standard image, anonymizes metadata and burned-in text."""
    try:
        # ----- Load Image ----- #
        if file_path.lower().endswith(".dcm"):
            dicom_file = pydicom.dcmread(file_path)
            dicom_file = anonymize_dicom_metadata(dicom_file)
            image_array = dicom_file.pixel_array

            if image_array.dtype != np.uint8:
                image_array = cv2.normalize(image_array, None, 0, 255, cv2.NORM_MINMAX).astype('uint8')
        else:
            image_array = cv2.imread(file_path)
            if image_array is None:
                raise ValueError(f"Could not read image: {file_path}")

        # Convert BGR to RGB
        if len(image_array.shape) == 3 and image_array.shape[2] == 3:
            image_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)

        # ----- Remove Burned-in PHI ----- #
        image_array = remove_text_from_image(image_array)

        return Image.fromarray(image_array)

    except Exception as e:
        raise RuntimeError(f"Error processing image {file_path}: {e}")
