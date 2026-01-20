import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.processing.batch_processor import BatchProcessor


def run_edge_case_batch():
    print(f"\n{'='*70}")
    print("Edge Case Batch Processing")
    print(f"{'='*70}\n")
    
    processor = BatchProcessor()
    edge_case_dir = Path("data/edge_cases")
    
    if not edge_case_dir.exists():
        print(f"Error: Edge case directory not found: {edge_case_dir}")
        print("\nPlease generate edge cases first:")
        print("  python scripts/generate_edge_cases.py")
        return
    
    case_types = [d for d in edge_case_dir.iterdir() if d.is_dir()]
    
    if not case_types:
        print(f"Error: No edge case subdirectories found in {edge_case_dir}")
        return
    
    print(f"Found {len(case_types)} edge case types:\n")
    for case_type in sorted(case_types):
        img_count = len(list(case_type.glob("*.jpg")))
        print(f"  {case_type.name}: {img_count} images")
    
    print(f"\n{'='*70}")
    print("Processing Edge Cases")
    print(f"{'='*70}\n")
    
    all_results = {}
    
    for case_type in sorted(case_types):
        case_name = case_type.name
        print(f"\nProcessing: {case_name}")
        print("-" * 70)
        
        output_file = f"data/outputs/edge_case_{case_name}_results.json"
        
        batch_result = processor.process_batch(str(case_type), None, output_file)
        
        all_results[case_name] = batch_result
        
        print(f"  Processed: {batch_result['total_processed']}")
        print(f"  Successful: {batch_result['successful']}")
        print(f"  Failed: {batch_result['failed']}")
        print(f"  Success Rate: {batch_result['success_rate']:.1f}%")
    
    print(f"\n{'='*70}")
    print("Edge Case Processing Summary")
    print(f"{'='*70}\n")
    
    print(f"{'Edge Case Type':<30} {'Total':<8} {'Success':<10} {'Failed':<8} {'Rate':<8}")
    print("-" * 70)
    
    for case_name, result in sorted(all_results.items()):
        print(f"{case_name:<30} {result['total_processed']:<8} "
              f"{result['successful']:<10} {result['failed']:<8} "
              f"{result['success_rate']:<7.1f}%")
    
    total_processed = sum(r['total_processed'] for r in all_results.values())
    total_successful = sum(r['successful'] for r in all_results.values())
    total_failed = sum(r['failed'] for r in all_results.values())
    overall_rate = (total_successful / total_processed * 100) if total_processed > 0 else 0
    
    print("-" * 70)
    print(f"{'TOTAL':<30} {total_processed:<8} {total_successful:<10} "
          f"{total_failed:<8} {overall_rate:<7.1f}%")
    
    print(f"\n{'='*70}")
    print("Robustness Analysis")
    print(f"{'='*70}\n")
    
    failure_rates = {
        name: (result['failed'] / result['total_processed'] * 100) if result['total_processed'] > 0 else 0
        for name, result in all_results.items()
    }
    
    sorted_by_difficulty = sorted(failure_rates.items(), key=lambda x: x[1], reverse=True)
    
    print("Most Challenging Edge Cases (by failure rate):\n")
    for i, (case_name, failure_rate) in enumerate(sorted_by_difficulty[:5], 1):
        severity = "🔴" if failure_rate > 50 else "🟡" if failure_rate > 20 else "🟢"
        print(f"{i}. {severity} {case_name:<30} {failure_rate:>5.1f}% failure rate")
    
    print(f"\n{'='*70}")
    print("Results saved to: data/outputs/edge_case_*_results.json")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run_edge_case_batch()
