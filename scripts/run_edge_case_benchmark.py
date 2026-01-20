import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.benchmarking.edge_case_benchmark import EdgeCaseBenchmark


def run_edge_case_benchmark():
    print(f"\n{'='*80}")
    print("EDGE CASE ROBUSTNESS BENCHMARK")
    print(f"{'='*80}\n")
    
    edge_case_dir = Path("data/outputs")
    edge_case_files = list(edge_case_dir.glob("edge_case_*_results.json"))
    
    if not edge_case_files:
        print("No edge case results found!")
        print("\nPlease run edge case processing first:")
        print("  1. python scripts/generate_edge_cases.py")
        print("  2. python scripts/run_edge_case_batch.py")
        return
    
    print(f"Found {len(edge_case_files)} edge case result files\n")
    
    benchmark = EdgeCaseBenchmark()
    benchmark.benchmark_all_edge_cases()
    
    print(f"\n{'='*80}")
    print("Edge Case Performance Comparison")
    print(f"{'='*80}\n")
    
    df = benchmark.generate_comparison_table()
    print(df.to_string(index=False))
    
    csv_path = "data/outputs/edge_case_comparison.csv"
    benchmark.export_csv(csv_path)
    
    print(f"\n{'='*80}")
    print("Generating Detailed Report")
    print(f"{'='*80}\n")
    
    report_path = benchmark.generate_report("data/outputs/edge_case_report.txt")
    
    print(f"\n{'='*80}")
    print("Most Challenging Edge Cases")
    print(f"{'='*80}\n")
    
    challenging = benchmark.identify_challenging_cases()
    
    for i, case in enumerate(challenging, 1):
        severity_icon = "🔴" if case['severity'] == 'High' else "🟡" if case['severity'] == 'Medium' else "🟢"
        print(f"{i}. {severity_icon} {case['edge_case']:<25} "
              f"Success: {case['success_rate']:>6.2f}%  "
              f"Failure: {case['failure_rate']:>6.2f}%  "
              f"Severity: {case['severity']}")
    
    print(f"\n{'='*80}")
    print("Robustness Summary")
    print(f"{'='*80}\n")
    
    high_severity = [c for c in challenging if c['severity'] == 'High']
    medium_severity = [c for c in challenging if c['severity'] == 'Medium']
    low_severity = [c for c in challenging if c['severity'] == 'Low']
    
    print(f"High Severity (Success < 50%):     {len(high_severity)} edge cases")
    print(f"Medium Severity (50% ≤ Success < 80%): {len(medium_severity)} edge cases")
    print(f"Low Severity (Success ≥ 80%):      {len(low_severity)} edge cases")
    
    total_success_rate = sum(c['success_rate'] for c in challenging) / len(challenging)
    
    print(f"\nOverall Robustness Score: {total_success_rate:.2f}%")
    
    if total_success_rate >= 80:
        print("Assessment: EXCELLENT - System is highly robust")
    elif total_success_rate >= 60:
        print("Assessment: GOOD - System handles most edge cases well")
    elif total_success_rate >= 40:
        print("Assessment: FAIR - System struggles with some edge cases")
    else:
        print("Assessment: POOR - System needs significant improvement")
    
    print(f"\n{'='*80}")
    print("Generated Files")
    print(f"{'='*80}\n")
    
    print(f"1. CSV Comparison: {csv_path}")
    print(f"2. Detailed Report: {report_path}")
    
    print(f"\n{'='*80}")
    print("Recommendations")
    print(f"{'='*80}\n")
    
    if high_severity:
        print("CRITICAL ISSUES FOUND:")
        for case in high_severity:
            print(f"   - {case['edge_case']}: {case['success_rate']:.2f}% success rate")
        print("\n   Recommended Actions:")
        print("   1. Implement image quality detection")
        print("   2. Add preprocessing for low-quality images")
        print("   3. Flag these cases for manual review")
    else:
        print("✓ No critical issues found!")
        print("  System demonstrates good robustness across edge cases")
    
    print()


if __name__ == "__main__":
    run_edge_case_benchmark()
