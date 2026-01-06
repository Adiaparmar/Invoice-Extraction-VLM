import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extraction.vlm_extractor import VLMExtractor
from src.extraction.ocr_baseline import OCRBaseline
from src.processing.table_detector import TableDetector
from src.utils.config_loader import load_config


def test_table_detection(image_path: str):
    print(f"\n{'='*70}")
    print("Testing Table Detection & Line Item Extraction")
    print(f"{'='*70}\n")
    
    print("Step 1: Extracting with OCR...")
    ocr = OCRBaseline()
    ocr_result = ocr.extract(image_path)
    
    if ocr_result['success']:
        print(f"✓ OCR extracted {len(ocr_result['bounding_boxes'])} text blocks")
    else:
        print(f"✗ OCR failed: {ocr_result.get('error')}")
    
    print("\nStep 2: Extracting with VLM (including line items)...")
    config = load_config()
    vlm = VLMExtractor(model=config['vlm']['models'][0])
    vlm_result = vlm.extract(image_path)
    
    if vlm_result['success']:
        print(f"✓ VLM extraction successful")
        print(f"  Model: {vlm_result['model']}")
        
        vlm_data = vlm_result['data']
        print(f"\nExtracted Fields:")
        print(f"  Company: {vlm_data.get('company')}")
        print(f"  Date: {vlm_data.get('date')}")
        print(f"  Total: {vlm_data.get('total')}")
        print(f"  Tax: {vlm_data.get('tax')}")
        
        raw_items = vlm_data.get('items', [])
        print(f"  Raw Items Count: {len(raw_items)}")
    else:
        print(f"✗ VLM failed: {vlm_result.get('error')}")
        return
    
    print("\nStep 3: Processing line items...")
    detector = TableDetector()
    
    table_result = detector.extract_line_items(
        vlm_output=vlm_result['data'],
        ocr_result=ocr_result
    )
    
    print(f"\n{'='*70}")
    print("Line Items Extraction Results")
    print(f"{'='*70}\n")
    
    items = table_result['items']
    
    if items:
        print(f"Found {len(items)} line items:\n")
        
        print(f"{'#':<4} {'Item Name':<30} {'Qty':<6} {'Price':<10} {'Total':<10} {'Valid':<6}")
        print("-" * 70)
        
        for i, item in enumerate(items, 1):
            valid_icon = "✓" if item.get('valid', True) else "✗"
            print(f"{i:<4} {item['name']:<30} {item['quantity']:<6.0f} "
                  f"${item['unit_price']:<9.2f} ${item['total']:<9.2f} {valid_icon:<6}")
        
        print("-" * 70)
        print(f"{'Calculated Total:':<42} ${table_result['calculated_total']:<9.2f}")
        print(f"{'Invoice Total:':<42} ${table_result['invoice_total']:<9.2f}")
        
        if table_result['totals_match']:
            print(f"\n✓ Totals match! Difference: $0.00")
        else:
            diff = abs(table_result['calculated_total'] - table_result['invoice_total'])
            print(f"\n✗ Totals don't match! Difference: ${diff:.2f}")
    else:
        print("No line items found")
    
    print(f"\n{'='*70}")
    print("Summary")
    print(f"{'='*70}")
    print(f"Item Count: {table_result['item_count']}")
    print(f"Confidence: {table_result['confidence']}")
    print(f"Source: {table_result['source']}")
    print(f"All Items Valid: {table_result['validation']['all_items_valid']}")
    
    if ocr_result['success'] and ocr_result['bounding_boxes']:
        print(f"\n{'='*70}")
        print("OCR Fallback Test")
        print(f"{'='*70}\n")
        
        ocr_items = detector.extract_from_ocr(ocr_result['bounding_boxes'])
        
        if ocr_items:
            print(f"OCR detected {len(ocr_items)} potential line items:\n")
            
            for i, item in enumerate(ocr_items[:5], 1):
                print(f"{i}. {item['name']:<30} Qty: {item['quantity']:<4.0f} "
                      f"Price: ${item['unit_price']:<8.2f} Total: ${item['total']:<8.2f}")
        else:
            print("OCR could not detect table structure")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_table_detection.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not Path(image_path).exists():
        print(f"Error: Image not found at {image_path}")
        sys.exit(1)
    
    test_table_detection(image_path)
