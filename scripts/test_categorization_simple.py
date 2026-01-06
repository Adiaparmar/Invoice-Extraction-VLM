import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extraction.vlm_extractor import VLMExtractor
from src.processing.table_detector import TableDetector
from src.processing.categorizer import ExpenseCategorizer
from src.utils.config_loader import load_config

image_path = "data/raw/X51005230616.jpg"

print("Testing Expense Categorization...")
print()

try:
    print("1. Extracting invoice...")
    config = load_config()
    vlm = VLMExtractor(model=config['vlm']['models'][0])
    vlm_result = vlm.extract(image_path)
    
    if vlm_result['success']:
        vendor = vlm_result['data'].get('company')
        total = vlm_result['data'].get('total')
        vlm_category = vlm_result['data'].get('category')  # Get VLM's category
        
        print(f"   Vendor: {vendor}")
        print(f"   Total: ${total}")
        print(f"   VLM Suggested Category: {vlm_category}")
        print()
        
        print("2. Processing items...")
        detector = TableDetector()
        table_result = detector.extract_line_items(vlm_result['data'])
        print(f"   Items: {table_result['item_count']}")
        print()
        
        print("3. Categorizing...")
        categorizer = ExpenseCategorizer()
        category_result = categorizer.categorize(
            vendor,
            table_result['items'],
            vlm_category  # Pass VLM category
        )
        
        print(f"   Final Category: {category_result['category'].upper()}")
        print(f"   Confidence: {category_result['confidence']}")
        print(f"   Source: {category_result['source']}")
        if category_result.get('matched_keywords'):
            print(f"   Keywords: {', '.join(category_result['matched_keywords'])}")
        print()
        
        print("4. Batch Example...")
        samples = [
            {'company': vendor, 'total': total, 'items': table_result['items']},
            {'company': 'Starbucks Coffee', 'total': '15.50', 'items': []},
            {'company': 'Uber', 'total': '25.00', 'items': []},
        ]
        
        categorized = categorizer.categorize_batch(samples)
        
        for inv in categorized:
            print(f"   {inv['company']:<40} → {inv['category']:<12} (${inv['total']})")
        
        print()
        summary = categorizer.get_category_summary(categorized)
        print(f"5. Summary: {summary['total_invoices']} invoices, {len(summary['categories'])} categories")
        
    else:
        print(f"   Error: {vlm_result.get('error')}")

except Exception as e:
    print(f"ERROR: {str(e)}")
    import traceback
    traceback.print_exc()
