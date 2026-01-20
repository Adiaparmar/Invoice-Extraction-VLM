import json
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
from collections import defaultdict


class ModelBenchmark:
    """Comprehensive benchmarking system for comparing VLM and OCR performance"""
    
    def __init__(self):
        self.metrics = {
            'field_accuracy': {},
            'extraction_success': {},
            'table_extraction': {},
            'category_accuracy': {},
            'processing_stats': {},
            'edge_case_robustness': {}
        }
    
    def load_results(self, filepath: str) -> Dict[str, Any]:
        """Load batch results from JSON file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def calculate_field_accuracy(self, results: List[Dict], model_name: str):
        """Calculate per-field accuracy against ground truth"""
        
        field_stats = {
            'company': {'correct': 0, 'total': 0, 'similarities': []},
            'date': {'correct': 0, 'total': 0, 'similarities': []},
            'total': {'correct': 0, 'total': 0, 'similarities': []},
            'address': {'correct': 0, 'total': 0, 'similarities': []}
        }
        
        for result in results:
            if not result.get('success'):
                continue
            
            validation = result.get('validation_result')
            if not validation:
                continue
            
            for field, field_result in validation.get('field_results', {}).items():
                if field in field_stats:
                    field_stats[field]['total'] += 1
                    
                    if field_result['status'] == 'correct':
                        field_stats[field]['correct'] += 1
                    
                    # Store similarity score
                    gt_sim = field_result.get('gt_similarity', 0)
                    field_stats[field]['similarities'].append(gt_sim)
        
        # Calculate accuracy percentages
        field_accuracy = {}
        for field, stats in field_stats.items():
            if stats['total'] > 0:
                accuracy = (stats['correct'] / stats['total']) * 100
                avg_similarity = sum(stats['similarities']) / len(stats['similarities']) if stats['similarities'] else 0
                field_accuracy[field] = {
                    'accuracy': round(accuracy, 2),
                    'avg_similarity': round(avg_similarity, 2),
                    'total_samples': stats['total']
                }
            else:
                field_accuracy[field] = {
                    'accuracy': 0.0,
                    'avg_similarity': 0.0,
                    'total_samples': 0
                }
        
        self.metrics['field_accuracy'][model_name] = field_accuracy
        return field_accuracy
    
    def calculate_extraction_success(self, results: List[Dict], model_name: str):
        """Calculate overall extraction success rate"""
        
        total = len(results)
        successful = sum(1 for r in results if r.get('success'))
        failed = total - successful
        
        # Count partial failures (missing fields)
        partial_failures = 0
        for result in results:
            if result.get('success'):
                invoice = result.get('invoice_data', {})
                missing_count = sum(1 for field in ['company', 'date', 'total'] 
                                   if not invoice.get(field))
                if missing_count > 0:
                    partial_failures += 1
        
        stats = {
            'total_invoices': total,
            'successful': successful,
            'failed': failed,
            'success_rate': round((successful / total * 100) if total > 0 else 0, 2),
            'partial_failures': partial_failures,
            'complete_success': successful - partial_failures
        }
        
        self.metrics['extraction_success'][model_name] = stats
        return stats
    
    def calculate_table_extraction(self, results: List[Dict], model_name: str):
        """Calculate table/line item extraction metrics"""
        
        total_with_items = 0
        items_extracted = 0
        totals_matched = 0
        avg_items_per_invoice = []
        
        for result in results:
            if not result.get('success'):
                continue
            
            table_result = result.get('table_result', {})
            item_count = table_result.get('item_count', 0)
            
            if item_count > 0:
                total_with_items += 1
                items_extracted += item_count
                avg_items_per_invoice.append(item_count)
                
                if table_result.get('totals_match'):
                    totals_matched += 1
        
        stats = {
            'invoices_with_items': total_with_items,
            'total_items_extracted': items_extracted,
            'avg_items_per_invoice': round(sum(avg_items_per_invoice) / len(avg_items_per_invoice), 2) if avg_items_per_invoice else 0,
            'totals_match_count': totals_matched,
            'totals_match_rate': round((totals_matched / total_with_items * 100) if total_with_items > 0 else 0, 2)
        }
        
        self.metrics['table_extraction'][model_name] = stats
        return stats
    
    def calculate_category_accuracy(self, results: List[Dict], model_name: str):
        """Calculate category classification accuracy"""
        
        category_dist = defaultdict(int)
        confidence_dist = defaultdict(int)
        
        for result in results:
            if not result.get('success'):
                continue
            
            invoice = result.get('invoice_data', {})
            category = invoice.get('category', 'other')
            confidence = invoice.get('category_confidence', 'low')
            
            category_dist[category] += 1
            confidence_dist[confidence] += 1
        
        total = sum(category_dist.values())
        
        stats = {
            'category_distribution': dict(category_dist),
            'confidence_distribution': dict(confidence_dist),
            'uncategorized_rate': round((category_dist.get('other', 0) / total * 100) if total > 0 else 0, 2),
            'high_confidence_rate': round((confidence_dist.get('high', 0) / total * 100) if total > 0 else 0, 2)
        }
        
        self.metrics['category_accuracy'][model_name] = stats
        return stats
    
    def calculate_error_metrics(self, results: List[Dict], model_name: str):
        """Calculate error rates and hallucinations"""
        
        total_validated = 0
        total_hallucinations = 0
        low_accuracy_count = 0
        
        for result in results:
            validation = result.get('validation_result')
            if not validation:
                continue
            
            total_validated += 1
            summary = validation.get('summary', {})
            
            hallucinations = summary.get('hallucinations', 0)
            accuracy = summary.get('accuracy', 0)
            
            total_hallucinations += hallucinations
            
            if accuracy < 50:
                low_accuracy_count += 1
        
        stats = {
            'total_validated': total_validated,
            'hallucination_count': total_hallucinations,
            'hallucination_rate': round((total_hallucinations / total_validated) if total_validated > 0 else 0, 2),
            'low_accuracy_count': low_accuracy_count,
            'low_accuracy_rate': round((low_accuracy_count / total_validated * 100) if total_validated > 0 else 0, 2)
        }
        
        self.metrics['processing_stats'][model_name] = stats
        return stats
    
    def benchmark_model(self, results_file: str, model_name: str):
        """Run complete benchmark on a model's results"""
        
        print(f"\nBenchmarking: {model_name}")
        print("-" * 70)
        
        results_data = self.load_results(results_file)
        results = results_data.get('results', [])
        
        print(f"  Loading {len(results)} results...")
        
        # Calculate all metrics
        self.calculate_field_accuracy(results, model_name)
        self.calculate_extraction_success(results, model_name)
        self.calculate_table_extraction(results, model_name)
        self.calculate_category_accuracy(results, model_name)
        self.calculate_error_metrics(results, model_name)
        
        print(f"  ✓ Benchmarking complete")
    
    def generate_comparison_table(self) -> pd.DataFrame:
        """Generate research-paper style comparison table"""
        
        models = list(self.metrics['extraction_success'].keys())
        
        comparison_data = []
        
        for model in models:
            row = {'Model': model}
            
            # Extraction Success
            ext_stats = self.metrics['extraction_success'][model]
            row['Success Rate (%)'] = ext_stats['success_rate']
            row['Total Processed'] = ext_stats['total_invoices']
            
            # Field Accuracy
            field_acc = self.metrics['field_accuracy'][model]
            row['Company Acc (%)'] = field_acc.get('company', {}).get('accuracy', 0)
            row['Date Acc (%)'] = field_acc.get('date', {}).get('accuracy', 0)
            row['Total Acc (%)'] = field_acc.get('total', {}).get('accuracy', 0)
            row['Address Acc (%)'] = field_acc.get('address', {}).get('accuracy', 0)
            
            # Average Field Accuracy
            field_accs = [field_acc.get(f, {}).get('accuracy', 0) for f in ['company', 'date', 'total', 'address']]
            row['Avg Field Acc (%)'] = round(sum(field_accs) / len(field_accs), 2)
            
            # Table Extraction
            table_stats = self.metrics['table_extraction'][model]
            row['Items Extracted'] = table_stats['total_items_extracted']
            row['Avg Items/Invoice'] = table_stats['avg_items_per_invoice']
            row['Totals Match (%)'] = table_stats['totals_match_rate']
            
            # Category
            cat_stats = self.metrics['category_accuracy'][model]
            row['High Conf Cat (%)'] = cat_stats['high_confidence_rate']
            
            # Errors
            err_stats = self.metrics['processing_stats'][model]
            row['Hallucination Rate'] = err_stats['hallucination_rate']
            
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        return df
    
    def generate_detailed_report(self, output_file: str):
        """Generate detailed benchmark report"""
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("MODEL BENCHMARKING REPORT\n")
            f.write("="*80 + "\n\n")
            
            models = list(self.metrics['extraction_success'].keys())
            
            # Overall Performance
            f.write("1. OVERALL PERFORMANCE\n")
            f.write("-"*80 + "\n\n")
            
            for model in models:
                stats = self.metrics['extraction_success'][model]
                f.write(f"{model}:\n")
                f.write(f"  Total Invoices: {stats['total_invoices']}\n")
                f.write(f"  Successful: {stats['successful']}\n")
                f.write(f"  Failed: {stats['failed']}\n")
                f.write(f"  Success Rate: {stats['success_rate']}%\n")
                f.write(f"  Complete Success: {stats['complete_success']}\n\n")
            
            # Field-Level Accuracy
            f.write("\n2. FIELD-LEVEL ACCURACY\n")
            f.write("-"*80 + "\n\n")
            
            f.write(f"{'Model':<20} {'Company':<12} {'Date':<12} {'Total':<12} {'Address':<12}\n")
            f.write("-"*80 + "\n")
            
            for model in models:
                field_acc = self.metrics['field_accuracy'][model]
                f.write(f"{model:<20} "
                       f"{field_acc.get('company', {}).get('accuracy', 0):<11.2f}% "
                       f"{field_acc.get('date', {}).get('accuracy', 0):<11.2f}% "
                       f"{field_acc.get('total', {}).get('accuracy', 0):<11.2f}% "
                       f"{field_acc.get('address', {}).get('accuracy', 0):<11.2f}%\n")
            
            # Table Extraction
            f.write("\n3. TABLE EXTRACTION PERFORMANCE\n")
            f.write("-"*80 + "\n\n")
            
            for model in models:
                stats = self.metrics['table_extraction'][model]
                f.write(f"{model}:\n")
                f.write(f"  Invoices with Items: {stats['invoices_with_items']}\n")
                f.write(f"  Total Items Extracted: {stats['total_items_extracted']}\n")
                f.write(f"  Avg Items per Invoice: {stats['avg_items_per_invoice']}\n")
                f.write(f"  Totals Match Rate: {stats['totals_match_rate']}%\n\n")
            
            # Error Analysis
            f.write("\n4. ERROR ANALYSIS\n")
            f.write("-"*80 + "\n\n")
            
            for model in models:
                stats = self.metrics['processing_stats'][model]
                f.write(f"{model}:\n")
                f.write(f"  Validated Samples: {stats['total_validated']}\n")
                f.write(f"  Hallucinations: {stats['hallucination_count']}\n")
                f.write(f"  Hallucination Rate: {stats['hallucination_rate']}\n")
                f.write(f"  Low Accuracy Count: {stats['low_accuracy_count']}\n")
                f.write(f"  Low Accuracy Rate: {stats['low_accuracy_rate']}%\n\n")
        
        print(f"\n✓ Detailed report saved to: {output_path}")
        return str(output_path)
    
    def export_latex_table(self, output_file: str):
        """Export comparison table in LaTeX format for research papers"""
        
        df = self.generate_comparison_table()
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("\\begin{table}[htbp]\n")
            f.write("\\centering\n")
            f.write("\\caption{Model Performance Comparison}\n")
            f.write("\\label{tab:model_comparison}\n")
            f.write("\\begin{tabular}{l" + "c" * (len(df.columns) - 1) + "}\n")
            f.write("\\hline\n")
            
            # Header
            f.write(" & ".join(df.columns) + " \\\\\n")
            f.write("\\hline\n")
            
            # Data rows
            for _, row in df.iterrows():
                values = [str(row[col]) for col in df.columns]
                f.write(" & ".join(values) + " \\\\\n")
            
            f.write("\\hline\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table}\n")
        
        print(f"✓ LaTeX table saved to: {output_path}")
        return str(output_path)
