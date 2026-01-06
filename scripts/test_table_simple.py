import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extraction.vlm_extractor import VLMExtractor
from src.extraction.ocr_baseline import OCRBaseline
from src.processing.table_detector import TableDetector
from src.utils.config_loader import load_config

image_path = "data/raw/X51005230616.jpg"

print("Testing Table Detection...")
print()

try:
    print("1. OCR Extraction...")
    ocr = OCRBaseline()
    ocr_result = ocr.extract(image_path)
    print(f"   OCR Success: {ocr_result['success']}")
    print(f"   Text blocks: {len(ocr_result['bounding_boxes'])}")
    print()
    
    print("2. VLM Extraction...")
    config = load_config()
    vlm = VLMExtractor(model=config['vlm']['models'][0])
    vlm_result = vlm.extract(image_path)
    print(f"   VLM Success: {vlm_result['success']}")
    
    if vlm_result['success']:
        print(f"   Company: {vlm_result['data'].get('company')}")
        print(f"   Total: {vlm_result['data'].get('total')}")
        print(f"   Items: {len(vlm_result['data'].get('items', []))}")
        print()
        
        print("3. Table Detection...")
        detector = TableDetector()
        table_result = detector.extract_line_items(vlm_result['data'], ocr_result)
        
        print(f"   Items found: {table_result['item_count']}")
        print(f"   Calculated total: ${table_result['calculated_total']}")
        print(f"   Invoice total: ${table_result['invoice_total']}")
        print(f"   Totals match: {table_result['totals_match']}")
        print(f"   Confidence: {table_result['confidence']}")
        print()
        
        if table_result['items']:
            print("   Line Items:")
            for i, item in enumerate(table_result['items'], 1):
                print(f"   {i}. {item['name']}: {item['quantity']} x ${item['unit_price']} = ${item['total']}")
    else:
        print(f"   Error: {vlm_result.get('error')}")

except Exception as e:
    print(f"ERROR: {str(e)}")
    import traceback
    traceback.print_exc()
