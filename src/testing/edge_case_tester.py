from typing import Dict, Any, List
from pathlib import Path
import json
from src.processing.batch_processor import BatchProcessor
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class EdgeCaseTester:
    """Test system robustness against various edge cases"""
    
    def __init__(self):
        self.processor = BatchProcessor()
        self.edge_cases = {
            'image_quality': {
                'description': 'Low quality, blurry, or degraded images',
                'tests': []
            },
            'text_issues': {
                'description': 'Handwritten, rotated, or unusual fonts',
                'tests': []
            },
            'layout_complexity': {
                'description': 'Complex layouts, multi-column, overlapping text',
                'tests': []
            },
            'data_anomalies': {
                'description': 'Missing fields, unusual formats, extreme values',
                'tests': []
            },
            'language_variants': {
                'description': 'Multi-language, special characters, currency symbols',
                'tests': []
            },
            'table_complexity': {
                'description': 'No tables, merged cells, nested tables',
                'tests': []
            }
        }
    
    def test_image_quality_issues(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze performance on low-quality images"""
        
        quality_issues = {
            'low_confidence_ocr': [],
            'vlm_failures': [],
            'partial_extraction': []
        }
        
        for result in results:
            if not result['success']:
                continue
            
            # Check OCR confidence
            if result.get('ocr_result'):
                text_blocks = result['ocr_result'].get('text_blocks', 0)
                if text_blocks < 10:  # Very few text blocks detected
                    quality_issues['low_confidence_ocr'].append({
                        'image': Path(result['image_path']).name,
                        'text_blocks': text_blocks
                    })
            
            # Check VLM extraction completeness
            invoice = result.get('invoice_data', {})
            missing_fields = []
            for field in ['company', 'date', 'total', 'address']:
                if not invoice.get(field):
                    missing_fields.append(field)
            
            if missing_fields:
                quality_issues['partial_extraction'].append({
                    'image': Path(result['image_path']).name,
                    'missing_fields': missing_fields
                })
        
        return {
            'category': 'image_quality',
            'total_issues': sum(len(v) for v in quality_issues.values()),
            'details': quality_issues,
            'severity': 'high' if quality_issues['vlm_failures'] else 'medium'
        }
    
    def test_missing_or_unusual_data(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Detect invoices with missing or unusual data patterns"""
        
        anomalies = {
            'missing_total': [],
            'missing_date': [],
            'missing_company': [],
            'unusual_amounts': [],
            'no_items': []
        }
        
        for result in results:
            if not result['success']:
                continue
            
            invoice = result.get('invoice_data', {})
            img_name = Path(result['image_path']).name
            
            # Check missing critical fields
            if not invoice.get('total'):
                anomalies['missing_total'].append(img_name)
            
            if not invoice.get('date'):
                anomalies['missing_date'].append(img_name)
            
            if not invoice.get('company'):
                anomalies['missing_company'].append(img_name)
            
            # Check unusual amounts
            try:
                total = float(invoice.get('total', 0))
                if total > 10000 or total < 0.01:
                    anomalies['unusual_amounts'].append({
                        'image': img_name,
                        'amount': total
                    })
            except (ValueError, TypeError):
                pass
            
            # Check items
            if invoice.get('item_count', 0) == 0:
                anomalies['no_items'].append(img_name)
        
        return {
            'category': 'data_anomalies',
            'total_issues': sum(len(v) if isinstance(v, list) else 0 for v in anomalies.values()),
            'details': anomalies,
            'severity': 'high' if anomalies['missing_total'] else 'low'
        }
    
    def test_table_extraction_edge_cases(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze table extraction challenges"""
        
        table_issues = {
            'no_items_extracted': [],
            'totals_mismatch': [],
            'single_item_only': [],
            'many_items': []
        }
        
        for result in results:
            if not result['success']:
                continue
            
            invoice = result.get('invoice_data', {})
            img_name = Path(result['image_path']).name
            item_count = invoice.get('item_count', 0)
            
            # No items
            if item_count == 0:
                table_issues['no_items_extracted'].append(img_name)
            
            # Single item (might be missing others)
            elif item_count == 1:
                table_issues['single_item_only'].append(img_name)
            
            # Many items (complex table)
            elif item_count > 20:
                table_issues['many_items'].append({
                    'image': img_name,
                    'item_count': item_count
                })
            
            # Totals mismatch
            if not invoice.get('totals_match', True):
                table_issues['totals_mismatch'].append({
                    'image': img_name,
                    'calculated': invoice.get('calculated_total'),
                    'invoice': invoice.get('total')
                })
        
        return {
            'category': 'table_complexity',
            'total_issues': sum(len(v) if isinstance(v, list) else 0 for v in table_issues.values()),
            'details': table_issues,
            'severity': 'medium'
        }
    
    def test_category_classification_errors(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Identify category classification issues"""
        
        category_issues = {
            'low_confidence': [],
            'uncategorized': [],
            'ambiguous': []
        }
        
        for result in results:
            if not result['success']:
                continue
            
            invoice = result.get('invoice_data', {})
            img_name = Path(result['image_path']).name
            
            category = invoice.get('category', 'other')
            confidence = invoice.get('category_confidence', 'low')
            
            # Uncategorized
            if category == 'other':
                category_issues['uncategorized'].append(img_name)
            
            # Low confidence
            if confidence == 'low':
                category_issues['low_confidence'].append({
                    'image': img_name,
                    'category': category,
                    'confidence': confidence
                })
            
            # Medium confidence (potentially ambiguous)
            if confidence == 'medium':
                category_issues['ambiguous'].append({
                    'image': img_name,
                    'category': category
                })
        
        return {
            'category': 'category_classification',
            'total_issues': sum(len(v) if isinstance(v, list) else 0 for v in category_issues.values()),
            'details': category_issues,
            'severity': 'low'
        }
    
    def test_validation_failures(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze validation failures against ground truth"""
        
        validation_issues = {
            'high_hallucination': [],
            'low_accuracy': [],
            'field_mismatches': {}
        }
        
        for result in results:
            if not result['success'] or not result.get('validation_result'):
                continue
            
            validation = result['validation_result']
            summary = validation['summary']
            img_name = Path(result['image_path']).name
            
            # High hallucination rate
            if summary['hallucinations'] > 0:
                validation_issues['high_hallucination'].append({
                    'image': img_name,
                    'hallucinations': summary['hallucinations']
                })
            
            # Low accuracy
            if summary['accuracy'] < 50:
                validation_issues['low_accuracy'].append({
                    'image': img_name,
                    'accuracy': summary['accuracy']
                })
            
            # Field-specific mismatches
            for field, field_result in validation['field_results'].items():
                if field_result['status'] == 'incorrect':
                    if field not in validation_issues['field_mismatches']:
                        validation_issues['field_mismatches'][field] = []
                    
                    validation_issues['field_mismatches'][field].append({
                        'image': img_name,
                        'vlm_value': field_result['vlm_value'],
                        'ground_truth': field_result['ground_truth'],
                        'similarity': field_result['gt_similarity']
                    })
        
        return {
            'category': 'validation_failures',
            'total_issues': (
                len(validation_issues['high_hallucination']) +
                len(validation_issues['low_accuracy']) +
                sum(len(v) for v in validation_issues['field_mismatches'].values())
            ),
            'details': validation_issues,
            'severity': 'high' if validation_issues['high_hallucination'] else 'medium'
        }
    
    def run_all_edge_case_tests(self, batch_results_file: str) -> Dict[str, Any]:
        """Run all edge case tests on batch results"""
        
        # Load batch results
        with open(batch_results_file, 'r', encoding='utf-8') as f:
            batch_data = json.load(f)
        
        results = batch_data['results']
        
        logger.info(f"Running edge case tests on {len(results)} results...")
        
        # Run all tests
        test_results = {
            'total_results_analyzed': len(results),
            'successful_extractions': sum(1 for r in results if r['success']),
            'failed_extractions': sum(1 for r in results if not r['success']),
            'edge_case_tests': {}
        }
        
        # Execute tests
        test_results['edge_case_tests']['image_quality'] = self.test_image_quality_issues(results)
        test_results['edge_case_tests']['data_anomalies'] = self.test_missing_or_unusual_data(results)
        test_results['edge_case_tests']['table_complexity'] = self.test_table_extraction_edge_cases(results)
        test_results['edge_case_tests']['category_classification'] = self.test_category_classification_errors(results)
        test_results['edge_case_tests']['validation_failures'] = self.test_validation_failures(results)
        
        # Calculate overall edge case summary
        total_edge_cases = sum(
            test['total_issues'] 
            for test in test_results['edge_case_tests'].values()
        )
        
        test_results['summary'] = {
            'total_edge_cases_found': total_edge_cases,
            'edge_case_rate': (total_edge_cases / len(results) * 100) if results else 0,
            'high_severity_count': sum(
                1 for test in test_results['edge_case_tests'].values() 
                if test['severity'] == 'high'
            )
        }
        
        return test_results
    
    def generate_edge_case_report(self, test_results: Dict[str, Any], output_file: str):
        """Generate detailed edge case report"""
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("EDGE CASE ANALYSIS REPORT\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"Total Results Analyzed: {test_results['total_results_analyzed']}\n")
            f.write(f"Successful Extractions: {test_results['successful_extractions']}\n")
            f.write(f"Failed Extractions: {test_results['failed_extractions']}\n\n")
            
            summary = test_results['summary']
            f.write(f"Total Edge Cases Found: {summary['total_edge_cases_found']}\n")
            f.write(f"Edge Case Rate: {summary['edge_case_rate']:.1f}%\n")
            f.write(f"High Severity Issues: {summary['high_severity_count']}\n\n")
            
            f.write("="*70 + "\n")
            f.write("DETAILED EDGE CASE BREAKDOWN\n")
            f.write("="*70 + "\n\n")
            
            for test_name, test_data in test_results['edge_case_tests'].items():
                f.write(f"\n{test_name.upper().replace('_', ' ')}\n")
                f.write("-"*70 + "\n")
                f.write(f"Total Issues: {test_data['total_issues']}\n")
                f.write(f"Severity: {test_data['severity']}\n\n")
                
                # Write details
                for issue_type, issues in test_data['details'].items():
                    if issues:
                        f.write(f"  {issue_type.replace('_', ' ').title()}: {len(issues) if isinstance(issues, list) else len(issues.values())}\n")
                        
                        # Show first 5 examples
                        if isinstance(issues, list):
                            for item in issues[:5]:
                                if isinstance(item, dict):
                                    f.write(f"    - {item}\n")
                                else:
                                    f.write(f"    - {item}\n")
                        elif isinstance(issues, dict):
                            for key, value in list(issues.items())[:5]:
                                f.write(f"    {key}: {len(value)} issues\n")
                
                f.write("\n")
        
        logger.info(f"Edge case report saved to {output_path}")
        
        # Also save JSON version
        json_path = output_path.with_suffix('.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(test_results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Edge case JSON saved to {json_path}")
        
        return str(output_path)
