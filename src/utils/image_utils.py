import base64
from pathlib import Path
from PIL import Image
import cv2
import numpy as np

def image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def preprocess_image(image_path: str, resize: tuple = None) -> np.ndarray:
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    if resize:
        img = cv2.resize(img, resize)
    
    return img

def validate_image(image_path: str) -> bool:
    try:
        img = Image.open(image_path)
        img.verify()
        return True
    except Exception:
        return False
