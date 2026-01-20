import json
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd


class EdgeCaseBenchmark:
    """Benchmark model performance on edge cases"""
    
    def __init__(self):
        self.edge_case_types = [
            '01_blurry',
            '02_low_contrast',
            '03_noisy',
            '04_rotated',
            '05_watermarked',
            '06_dark',
            '07_overexposed',
            '08_compressed',
            '09_partial_crop',
            '10_skewed'
        ]
        
        self.edge_case_names = {
            '01_blurry': 'Blurry',
            '02_low_contrast': 'Low Contrast',
            '03_noisy': 'Noisy',
            '04_rotated': 'Rotated',
            '05_watermarked': 'Watermarked',
            '06_dark': 'Dark/Underexposed',
            '07_overexposed': 'Overexposed',
            '08_compressed': 'Compressed',
            '09_partial_crop': 'Partial Crop',
            '10_skewed': 'Skewed/Distorted'
        }
        
        self.results = {}
    
    def load_edge_case_results(self, edge_case_type: str) -> Dict[str, Any]:
        """Load results for a specific edge case type"""
        filepath = f"data/outputs/edge_case_{edge_case_type}_results.json"
        
        if not Path(filepath).exists():
            return None
        
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def analyze_edge_case(self, edge_case_type: str) -> Dict[str, Any]:
        """Analyze performance on a specific edge case"""
        
        data = self.load_edge_case_results(edge_case_type)
        
        if not data:
            return {
                'edge_case': edge_case_type,
                'total': 0,
                'successful': 0,
                'failed': 0,
                'success_rate': 0.0,
                'avg_field_accuracy': 0.0,
                'items_extracted': 0
            }
        
        results = data.get('results', [])
        
        total = len(results)
        successful = sum(1 for r in results if r.get('success'))
        failed = total - successful
        
        # Calculate field accuracy
        field_accuracies = []
        items_extracted = 0
        
        for result in results:
            if not result.get('success'):
                continue
            
            # Check if critical fields are present
            invoice = result.get('invoice_data', {})
            fields_present = sum(1 for field in ['company', 'date', 'total'] 
                               if invoice.get(field))
            field_accuracies.append(fields_present / 3 * 100)
            
            # Count items
            items_extracted += invoice.get('item_count', 0)
        
        avg_field_accuracy = sum(field_accuracies) / len(field_accuracies) if field_accuracies else 0
        
        return {
            'edge_case': edge_case_type,
            'total': total,
            'successful': successful,
            'failed': failed,
            'success_rate': round((successful / total * 100) if total > 0 else 0, 2),
            'avg_field_accuracy': round(avg_field_accuracy, 2),
            'items_extracted': items_extracted,
            'avg_items_per_invoice': round(items_extracted / successful, 2) if successful > 0 else 0
        }
    
    def benchmark_all_edge_cases(self):
        """Benchmark all edge case types"""
        
        print(f"\n{'='*80}")
        print("EDGE CASE PERFORMANCE BENCHMARK")
        print(f"{'='*80}\n")
        
        for edge_case_type in self.edge_case_types:
            print(f"Analyzing: {self.edge_case_names[edge_case_type]}...")
            stats = self.analyze_edge_case(edge_case_type)
            self.results[edge_case_type] = stats
        
        print("\n✓ All edge cases analyzed")
    
    def generate_comparison_table(self) -> pd.DataFrame:
        """Generate edge case comparison table"""
        
        data = []
        
        for edge_case_type in self.edge_case_types:
            stats = self.results.get(edge_case_type, {})
            
            row = {
                'Edge Case': self.edge_case_names[edge_case_type],
                'Total Images': stats.get('total', 0),
                'Successful': stats.get('successful', 0),
                'Failed': stats.get('failed', 0),
                'Success Rate (%)': stats.get('success_rate', 0),
                'Avg Field Accuracy (%)': stats.get('avg_field_accuracy', 0),
                'Items Extracted': stats.get('items_extracted', 0),
                'Avg Items/Invoice': stats.get('avg_items_per_invoice', 0)
            }
            
            data.append(row)
        
        df = pd.DataFrame(data)
        return df
    
    def identify_challenging_cases(self) -> List[Dict[str, Any]]:
        """Identify most challenging edge cases"""
        
        ranked = []
        
        for edge_case_type, stats in self.results.items():
            ranked.append({
                'edge_case': self.edge_case_names[edge_case_type],
                'success_rate': stats.get('success_rate', 0),
                'failure_rate': 100 - stats.get('success_rate', 0),
                'severity': self._get_severity(stats.get('success_rate', 0))
            })
        
        # Sort by failure rate (descending)
        ranked.sort(key=lambda x: x['failure_rate'], reverse=True)
        
        return ranked
    
    def _get_severity(self, success_rate: float) -> str:
        """Determine severity level based on success rate"""
        if success_rate >= 80:
            return 'Low'
        elif success_rate >= 50:
            return 'Medium'
        else:
            return 'High'
    
    def generate_report(self, output_file: str):
        """Generate detailed edge case report"""
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("EDGE CASE PERFORMANCE REPORT\n")
            f.write("="*80 + "\n\n")
            
            # Overall Summary
            total_images = sum(s.get('total', 0) for s in self.results.values())
            total_successful = sum(s.get('successful', 0) for s in self.results.values())
            total_failed = sum(s.get('failed', 0) for s in self.results.values())
            overall_success_rate = (total_successful / total_images * 100) if total_images > 0 else 0
            
            f.write("OVERALL SUMMARY\n")
            f.write("-"*80 + "\n")
            f.write(f"Total Edge Case Images: {total_images}\n")
            f.write(f"Successful Extractions: {total_successful}\n")
            f.write(f"Failed Extractions: {total_failed}\n")
            f.write(f"Overall Success Rate: {overall_success_rate:.2f}%\n\n")
            
            # Per Edge Case Performance
            f.write("\nPERFORMANCE BY EDGE CASE TYPE\n")
            f.write("-"*80 + "\n\n")
            
            f.write(f"{'Edge Case':<25} {'Total':<8} {'Success':<10} {'Failed':<8} {'Rate':<10} {'Field Acc':<12}\n")
            f.write("-"*80 + "\n")
            
            for edge_case_type in self.edge_case_types:
                stats = self.results[edge_case_type]
                name = self.edge_case_names[edge_case_type]
                
                f.write(f"{name:<25} {stats['total']:<8} {stats['successful']:<10} "
                       f"{stats['failed']:<8} {stats['success_rate']:<9.2f}% "
                       f"{stats['avg_field_accuracy']:<11.2f}%\n")
            
            # Challenging Cases
            f.write("\n\nMOST CHALLENGING EDGE CASES\n")
            f.write("-"*80 + "\n\n")
            
            challenging = self.identify_challenging_cases()
            
            for i, case in enumerate(challenging[:5], 1):
                severity_icon = "🔴" if case['severity'] == 'High' else "🟡" if case['severity'] == 'Medium' else "🟢"
                f.write(f"{i}. {case['edge_case']:<25} "
                       f"Success: {case['success_rate']:.2f}% "
                       f"Failure: {case['failure_rate']:.2f}% "
                       f"Severity: {case['severity']}\n")
            
            # Robustness Analysis
            f.write("\n\nROBUSTNESS ANALYSIS\n")
            f.write("-"*80 + "\n\n")
            
            high_severity = [c for c in challenging if c['severity'] == 'High']
            medium_severity = [c for c in challenging if c['severity'] == 'Medium']
            low_severity = [c for c in challenging if c['severity'] == 'Low']
            
            f.write(f"High Severity Cases (Success < 50%): {len(high_severity)}\n")
            f.write(f"Medium Severity Cases (50% ≤ Success < 80%): {len(medium_severity)}\n")
            f.write(f"Low Severity Cases (Success ≥ 80%): {len(low_severity)}\n\n")
            
            if high_severity:
                f.write("\nCritical Issues:\n")
                for case in high_severity:
                    f.write(f"  - {case['edge_case']}: {case['success_rate']:.2f}% success rate\n")
            
            # Recommendations
            f.write("\n\nRECOMMENDATIONS\n")
            f.write("-"*80 + "\n\n")
            
            if high_severity:
                f.write("1. CRITICAL: Address high-severity edge cases:\n")
                for case in high_severity:
                    f.write(f"   - {case['edge_case']}: Consider preprocessing or manual review\n")
                f.write("\n")
            
            if medium_severity:
                f.write("2. MEDIUM PRIORITY: Improve handling of:\n")
                for case in medium_severity[:3]:
                    f.write(f"   - {case['edge_case']}: May benefit from image enhancement\n")
                f.write("\n")
            
            f.write("3. GENERAL: Consider implementing:\n")
            f.write("   - Image quality detection and warnings\n")
            f.write("   - Preprocessing pipeline for low-quality images\n")
            f.write("   - Confidence-based flagging for manual review\n")
        
        print(f"\n✓ Edge case report saved to: {output_path}")
        return str(output_path)
    
    def export_csv(self, output_file: str):
        """Export edge case comparison to CSV"""
        
        df = self.generate_comparison_table()
        df.to_csv(output_file, index=False)
        print(f"✓ CSV exported to: {output_file}")
        return output_file
