import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from paddleocr import PaddleOCR

if __name__ == "__main__":
    image_path = "data/raw/X51005230616.jpg"
    
    print("Accessing as dictionary...\n")
    
    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang='en'
    )
    
    result = ocr.predict(image_path)
    ocr_result = result[0]
    
    print(f"Keys: {list(ocr_result.keys())}\n")
    
    if 'rec_texts' in ocr_result:
        rec_texts = ocr_result['rec_texts']
        print(f"Found rec_texts! Length: {len(rec_texts)}\n")
        print("First 10 texts:")
        for i, text in enumerate(rec_texts[:10]):
            print(f"  {i+1}. {text}")
