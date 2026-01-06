import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extraction.vlm_extractor import VLMExtractor
from src.extraction.ocr_baseline import OCRBaseline
from src.utils.config_loader import load_config


def test_vlm_extraction(image_path: str):
    print(f"\n{'='*60}")
    print("Testing VLM Extraction")
    print(f"{'='*60}\n")
    
    config = load_config()
    model = config['vlm']['models'][0]
    
    extractor = VLMExtractor(
        model=model,
        timeout=config['vlm']['timeout'],
        max_retries=config['vlm']['max_retries']
    )
    
    result = extractor.extract(image_path)
    
    print(f"Model: {result['model']}")
    print(f"Success: {result['success']}")
    
    if result['success']:
        print("\nExtracted Data:")
        for key, value in result['data'].items():
            print(f"  {key}: {value}")
    else:
        print(f"\nError: {result.get('error', 'Unknown error')}")


def test_ocr_extraction(image_path: str):
    print(f"\n{'='*60}")
    print("Testing OCR Baseline")
    print(f"{'='*60}\n")
    
    ocr = OCRBaseline()
    result = ocr.extract(image_path)
    
    print(f"Success: {result['success']}")
    
    if result['success']:
        print("\nExtracted Fields:")
        for key, value in result['extracted_fields'].items():
            print(f"  {key}: {value}")
        
        print(f"\nTotal text blocks detected: {len(result['bounding_boxes'])}")
    else:
        print(f"\nError: {result.get('error', 'Unknown error')}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_extraction.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not Path(image_path).exists():
        print(f"Error: Image not found at {image_path}")
        sys.exit(1)
    
    test_ocr_extraction(image_path)
    test_vlm_extraction(image_path)
