import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def view_individual_result(json_path: str):
    """Display a formatted view of an individual result JSON"""
    
    with open(json_path, 'r', encoding='utf-8') as f:
        result = json.load(f)
    
    print(f"\n{'='*70}")
    print(f"Invoice Result: {Path(json_path).name}")
    print(f"{'='*70}\n")
    
    # Basic Info
    print(f"Image: {result['image_path']}")
    print(f"Success: {'✓' if result['success'] else '✗'}")
    
    if result['errors']:
        print(f"Errors: {', '.join(result['errors'])}")
    
    print()
    
    # Invoice Data
    if 'invoice_data' in result:
        invoice = result['invoice_data']
        print(f"{'='*70}")
        print("INVOICE DATA")
        print(f"{'='*70}\n")
        
        print(f"Company: {invoice.get('company', 'N/A')}")
        print(f"Date: {invoice.get('date', 'N/A')}")
        print(f"Invoice #: {invoice.get('invoice_number', 'N/A')}")
        print(f"Total: ${invoice.get('total', 'N/A')}")
        print(f"Tax: ${invoice.get('tax', 'N/A')}")
        print(f"Category: {invoice.get('category', 'N/A')} ({invoice.get('category_confidence', 'N/A')})")
        print(f"Category Source: {invoice.get('category_source', 'N/A')}")
        print()
        
        # Line Items
        if invoice.get('items'):
            print(f"{'='*70}")
            print(f"LINE ITEMS ({invoice.get('item_count', 0)} items)")
            print(f"{'='*70}\n")
            
            for i, item in enumerate(invoice['items'], 1):
                print(f"{i}. {item.get('description', 'N/A')}")
                print(f"   Qty: {item.get('quantity', 'N/A')} × ${item.get('unit_price', 'N/A')} = ${item.get('total', 'N/A')}")
            
            print(f"\nCalculated Total: ${invoice.get('calculated_total', 'N/A')}")
            print(f"Totals Match: {'✓' if invoice.get('totals_match') else '✗'}")
            print()
    
    # Validation Results
    if result.get('validation_result'):
        validation = result['validation_result']
        summary = validation['summary']
        
        print(f"{'='*70}")
        print("VALIDATION RESULTS")
        print(f"{'='*70}\n")
        
        print(f"Accuracy: {summary['accuracy']:.1f}%")
        print(f"Correct Fields: {summary['correct_fields']}")
        print(f"Missing Fields: {summary['missing_fields']}")
        print(f"Hallucinations: {summary['hallucinations']}")
        print()
        
        # Field-by-field comparison
        if 'field_comparison' in validation:
            print("Field Comparison:")
            for field, data in validation['field_comparison'].items():
                match_symbol = '✓' if data.get('match') else '✗'
                print(f"  {match_symbol} {field}: {data.get('predicted')} vs {data.get('ground_truth')}")
            print()
    
    # VLM Result Summary
    if result.get('vlm_result'):
        vlm = result['vlm_result']
        print(f"{'='*70}")
        print("VLM EXTRACTION")
        print(f"{'='*70}\n")
        
        print(f"Model: {vlm.get('model', 'N/A')}")
        print(f"Success: {'✓' if vlm.get('success') else '✗'}")
        if not vlm.get('success'):
            print(f"Error: {vlm.get('error', 'N/A')}")
        print()
    
    # OCR Result Summary
    if result.get('ocr_result'):
        ocr = result['ocr_result']
        print(f"{'='*70}")
        print("OCR EXTRACTION")
        print(f"{'='*70}\n")
        
        print(f"Success: {'✓' if ocr.get('success') else '✗'}")
        print(f"Text Blocks: {ocr.get('text_blocks', 0)}")
        print()
    
    print(f"{'='*70}\n")


def summarize_all_results(results_dir: str):
    """Generate a summary of all individual results"""
    
    results_path = Path(results_dir)
    json_files = list(results_path.glob("*_result.json"))
    
    if not json_files:
        print(f"No result files found in {results_dir}")
        return
    
    print(f"\n{'='*70}")
    print(f"Summary of {len(json_files)} Invoice Results")
    print(f"{'='*70}\n")
    
    successful = 0
    failed = 0
    categories = {}
    total_accuracy = 0
    validated_count = 0
    
    for json_file in json_files:
        with open(json_file, 'r', encoding='utf-8') as f:
            result = json.load(f)
        
        if result['success']:
            successful += 1
            
            # Category distribution
            if 'invoice_data' in result:
                category = result['invoice_data'].get('category', 'Unknown')
                categories[category] = categories.get(category, 0) + 1
            
            # Validation stats
            if result.get('validation_result'):
                validated_count += 1
                total_accuracy += result['validation_result']['summary']['accuracy']
        else:
            failed += 1
    
    print(f"Total Processed: {len(json_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Success Rate: {(successful/len(json_files)*100):.1f}%\n")
    
    if validated_count > 0:
        print(f"Validated: {validated_count}")
        print(f"Average Accuracy: {(total_accuracy/validated_count):.1f}%\n")
    
    if categories:
        print("Category Distribution:")
        for category, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / len(json_files)) * 100
            print(f"  {category:<20} {count:>3} ({percentage:>5.1f}%)")
    
    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="View individual invoice result JSON files")
    parser.add_argument("--file", "-f", help="Path to individual result JSON file")
    parser.add_argument("--dir", "-d", help="Directory containing result JSON files (for summary)")
    
    args = parser.parse_args()
    
    if args.file:
        view_individual_result(args.file)
    elif args.dir:
        summarize_all_results(args.dir)
    else:
        print("Usage:")
        print("  View single result: python view_results.py -f data/outputs/individual_results/X51005230616_result.json")
        print("  Summarize all: python view_results.py -d data/outputs/individual_results")
