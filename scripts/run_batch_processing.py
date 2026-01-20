import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.processing.batch_processor import BatchProcessor


def run_sroie_batch():
    print(f"\n{'='*70}")
    print("SROIE Dataset Batch Processing")
    print(f"{'='*70}\n")
    
    processor = BatchProcessor()
    
    image_dir = "data/test/img"
    ground_truth_dir = "data/test/entities"
    output_file = "data/outputs/sroie_batch_results.json"
    
    print(f"Image Directory: {image_dir}")
    print(f"Ground Truth Directory: {ground_truth_dir}")
    print(f"Output File: {output_file}\n")
    
    if not Path(image_dir).exists():
        print(f"❌ Error: Image directory not found: {image_dir}")
        print("Please ensure the SROIE dataset is in data/test/")
        return
    
    print("Starting batch processing...\n")
    
    batch_result = processor.process_batch(image_dir, ground_truth_dir, output_file)
    
    print(f"\n{'='*70}")
    print("Batch Processing Complete")
    print(f"{'='*70}\n")
    
    print(f"Total Processed: {batch_result['total_processed']}")
    print(f"Successful: {batch_result['successful']}")
    print(f"Failed: {batch_result['failed']}")
    print(f"Success Rate: {batch_result['success_rate']:.1f}%\n")
    
    stats = processor.get_batch_statistics(batch_result)
    
    print(f"{'='*70}")
    print("Statistics")
    print(f"{'='*70}\n")
    
    print(f"VLM Errors: {stats['vlm_errors']}")
    print(f"OCR Errors: {stats['ocr_errors']}\n")
    
    if stats['validation_stats']['total_validated'] > 0:
        print("Validation Statistics:")
        print(f"  Validated: {stats['validation_stats']['total_validated']}")
        print(f"  Average Accuracy: {stats['validation_stats']['average_accuracy']:.1f}%")
        print(f"  Hallucinations: {stats['validation_stats']['hallucinations']}\n")
    
    print(f"Totals Match Rate: {stats['totals_match_rate']:.1f}%\n")
    
    if stats['category_distribution']:
        print("Category Distribution:")
        for category, count in sorted(stats['category_distribution'].items(), key=lambda x: x[1], reverse=True):
            percentage = (count / batch_result['total_processed']) * 100
            print(f"  {category:<15} {count:>3} ({percentage:>5.1f}%)")
        print()
    
    print(f"{'='*70}")
    print("Generating Reports")
    print(f"{'='*70}\n")
    
    reports = processor.generate_batch_reports(batch_result, "sroie_dataset_report")
    
    for report_type, path in reports.items():
        print(f"✓ {report_type.upper()}: {path}")
    
    print(f"\n{'='*70}")
    print(f"Full results saved to: {output_file}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run_sroie_batch()
