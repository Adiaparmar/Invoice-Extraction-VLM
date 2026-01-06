import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.extraction.vlm_extractor import VLMExtractor
from src.processing.table_detector import TableDetector
from src.processing.categorizer import ExpenseCategorizer
from src.utils.config_loader import load_config


def test_categorization(image_path: str):
    print(f"\n{'='*70}")
    print("Testing Expense Categorization")
    print(f"{'='*70}\n")
    
    print("Step 1: Extracting invoice data...")
    config = load_config()
    vlm = VLMExtractor(model=config['vlm']['models'][0])
    vlm_result = vlm.extract(image_path)
    
    if not vlm_result['success']:
        print(f"✗ VLM extraction failed: {vlm_result.get('error')}")
        return
    
    invoice_data = vlm_result['data']
    print(f"✓ Extracted invoice from: {invoice_data.get('company')}")
    print(f"  Total: ${invoice_data.get('total')}")
    print()
    
    print("Step 2: Processing line items...")
    detector = TableDetector()
    table_result = detector.extract_line_items(invoice_data)
    
    print(f"✓ Found {table_result['item_count']} line items")
    print()
    
    print("Step 3: Categorizing expense...")
    categorizer = ExpenseCategorizer()
    
    category_result = categorizer.categorize(
        vendor_name=invoice_data.get('company'),
        items=table_result['items']
    )
    
    print(f"\n{'='*70}")
    print("Categorization Results")
    print(f"{'='*70}\n")
    
    print(f"Vendor: {invoice_data.get('company')}")
    print(f"Category: {category_result['category'].upper()}")
    print(f"Confidence: {category_result['confidence']}")
    print(f"Source: {category_result['source']}")
    
    if category_result.get('matched_keywords'):
        print(f"Matched Keywords: {', '.join(category_result['matched_keywords'])}")
    
    print(f"\n{'='*70}")
    print("Invoice Summary")
    print(f"{'='*70}\n")
    
    print(f"Company: {invoice_data.get('company')}")
    print(f"Date: {invoice_data.get('date')}")
    print(f"Total: ${invoice_data.get('total')}")
    print(f"Category: {category_result['category']}")
    
    if table_result['items']:
        print(f"\nLine Items ({len(table_result['items'])}):")
        for i, item in enumerate(table_result['items'][:10], 1):
            print(f"  {i}. {item['name']}: ${item['total']}")
    
    print(f"\n{'='*70}")
    print("Batch Categorization Example")
    print(f"{'='*70}\n")
    
    sample_invoices = [
        {
            'company': invoice_data.get('company'),
            'total': invoice_data.get('total'),
            'items': table_result['items']
        },
        {
            'company': 'Starbucks Coffee',
            'total': '15.50',
            'items': []
        },
        {
            'company': 'Uber Technologies',
            'total': '25.00',
            'items': []
        },
        {
            'company': 'Office Depot',
            'total': '45.75',
            'items': []
        }
    ]
    
    categorized = categorizer.categorize_batch(sample_invoices)
    
    print("Sample invoices categorized:\n")
    for inv in categorized:
        print(f"  {inv['company']:<30} → {inv['category']:<15} (${inv['total']})")
    
    summary = categorizer.get_category_summary(categorized)
    
    print(f"\n{'='*70}")
    print("Category Summary")
    print(f"{'='*70}\n")
    
    print(f"Total Invoices: {summary['total_invoices']}")
    print(f"Uncategorized: {summary['uncategorized']} ({summary['uncategorized_percentage']}%)\n")
    
    print(f"{'Category':<15} {'Count':<8} {'Total':<12} {'Percentage':<10}")
    print("-" * 70)
    
    for category, stats in sorted(summary['categories'].items()):
        print(f"{category:<15} {stats['count']:<8} ${stats['total_amount']:<11.2f} {stats['percentage']:<10.1f}%")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_categorization.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not Path(image_path).exists():
        print(f"Error: Image not found at {image_path}")
        sys.exit(1)
    
    test_categorization(image_path)
