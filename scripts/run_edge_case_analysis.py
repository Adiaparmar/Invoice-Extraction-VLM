import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.testing.edge_case_tester import EdgeCaseTester


def run_edge_case_analysis():
    print(f"\n{'='*70}")
    print("Edge Case Analysis")
    print(f"{'='*70}\n")
    
    batch_results_file = "data/outputs/sroie_batch_results.json"
    
    if not Path(batch_results_file).exists():
        print(f"Error: Batch results not found: {batch_results_file}")
        print("\nPlease run batch processing first:")
        print("  python scripts/run_batch_processing.py")
        return
    
    print(f"Analyzing results from: {batch_results_file}\n")
    
    tester = EdgeCaseTester()
    
    print("Running edge case tests...")
    test_results = tester.run_all_edge_case_tests(batch_results_file)
    
    print(f"\n{'='*70}")
    print("Edge Case Analysis Summary")
    print(f"{'='*70}\n")
    
    print(f"Total Results Analyzed: {test_results['total_results_analyzed']}")
    print(f"Successful Extractions: {test_results['successful_extractions']}")
    print(f"Failed Extractions: {test_results['failed_extractions']}\n")
    
    summary = test_results['summary']
    print(f"Total Edge Cases Found: {summary['total_edge_cases_found']}")
    print(f"Edge Case Rate: {summary['edge_case_rate']:.1f}%")
    print(f"High Severity Issues: {summary['high_severity_count']}\n")
    
    print(f"{'='*70}")
    print("Edge Case Breakdown by Category")
    print(f"{'='*70}\n")
    
    for test_name, test_data in test_results['edge_case_tests'].items():
        severity_icon = "🔴" if test_data['severity'] == 'high' else "🟡" if test_data['severity'] == 'medium' else "🟢"
        print(f"{severity_icon} {test_name.upper().replace('_', ' ')}")
        print(f"   Issues: {test_data['total_issues']}")
        print(f"   Severity: {test_data['severity']}")
        
        details = test_data['details']
        for issue_type, issues in details.items():
            if issues:
                count = len(issues) if isinstance(issues, list) else sum(len(v) for v in issues.values())
                if count > 0:
                    print(f"   - {issue_type.replace('_', ' ').title()}: {count}")
        print()
    
    print(f"{'='*70}")
    print("Generating Detailed Report")
    print(f"{'='*70}\n")
    
    report_file = "data/outputs/edge_case_report.txt"
    report_path = tester.generate_edge_case_report(test_results, report_file)
    
    print(f"✓ Text Report: {report_path}")
    print(f"✓ JSON Report: {Path(report_path).with_suffix('.json')}\n")
    
    print(f"{'='*70}")
    print("Critical Issues Requiring Attention")
    print(f"{'='*70}\n")
    
    critical_found = False
    
    for test_name, test_data in test_results['edge_case_tests'].items():
        if test_data['severity'] == 'high' and test_data['total_issues'] > 0:
            critical_found = True
            print(f"   {test_name.upper().replace('_', ' ')}")
            print(f"   {test_data['total_issues']} issues found")
            print()
    
    if not critical_found:
        print("✓ No critical issues found!")
    
    print(f"\n{'='*70}")
    print("Analysis Complete")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run_edge_case_analysis()
