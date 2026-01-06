import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extraction.ocr_baseline import OCRBaseline

if __name__ == "__main__":
    image_path = "data/raw/X51005230616.jpg"
    
    print("Testing OCR Extraction...")
    print(f"Image: {image_path}\n")
    
    ocr = OCRBaseline()
    result = ocr.extract(image_path)
    
    print(f"Success: {result['success']}")
    
    if result['success']:
        print(f"\nFull Text:\n{result['full_text'][:500]}")
        print(f"\nExtracted Fields:")
        for key, value in result['extracted_fields'].items():
            print(f"  {key}: {value}")
    else:
        print(f"\nError: {result.get('error', 'Unknown')}")
