import json
import csv
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class ReportGenerator:
    def __init__(self, output_dir: str = "data/outputs/reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_json_report(
        self,
        invoices: List[Dict[str, Any]],
        filename: Optional[str] = None
    ) -> str:
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"invoice_report_{timestamp}.json"
        
        output_path = self.output_dir / filename
        
        report = {
            'generated_at': datetime.now().isoformat(),
            'total_invoices': len(invoices),
            'invoices': invoices,
            'summary': self._generate_summary(invoices)
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        logger.info(f"JSON report generated: {output_path}")
        return str(output_path)
    
    def generate_csv_report(
        self,
        invoices: List[Dict[str, Any]],
        filename: Optional[str] = None
    ) -> str:
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"invoice_report_{timestamp}.csv"
        
        output_path = self.output_dir / filename
        
        if not invoices:
            logger.warning("No invoices to export to CSV")
            return str(output_path)
        
        fieldnames = [
            'company', 'date', 'total', 'tax', 'category',
            'category_confidence', 'item_count', 'address'
        ]
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            
            for invoice in invoices:
                row = {
                    'company': invoice.get('company', ''),
                    'date': invoice.get('date', ''),
                    'total': invoice.get('total', ''),
                    'tax': invoice.get('tax', ''),
                    'category': invoice.get('category', ''),
                    'category_confidence': invoice.get('category_confidence', ''),
                    'item_count': len(invoice.get('items', [])),
                    'address': invoice.get('address', '')
                }
                writer.writerow(row)
        
        logger.info(f"CSV report generated: {output_path}")
        return str(output_path)
    
    def generate_summary_report(
        self,
        invoices: List[Dict[str, Any]],
        filename: Optional[str] = None
    ) -> str:
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"summary_report_{timestamp}.txt"
        
        output_path = self.output_dir / filename
        
        summary = self._generate_summary(invoices)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("EXPENSE REPORT SUMMARY\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Invoices: {summary['total_invoices']}\n")
            f.write(f"Total Amount: ${summary['total_amount']:.2f}\n")
            f.write(f"Average Amount: ${summary['average_amount']:.2f}\n\n")
            
            f.write("="*70 + "\n")
            f.write("BREAKDOWN BY CATEGORY\n")
            f.write("="*70 + "\n\n")
            
            f.write(f"{'Category':<20} {'Count':<10} {'Total':<15} {'Percentage':<10}\n")
            f.write("-"*70 + "\n")
            
            for category, stats in sorted(summary['by_category'].items()):
                f.write(f"{category:<20} {stats['count']:<10} "
                       f"${stats['total']:<14.2f} {stats['percentage']:<10.1f}%\n")
            
            f.write("\n" + "="*70 + "\n")
            f.write("TOP VENDORS\n")
            f.write("="*70 + "\n\n")
            
            for i, vendor in enumerate(summary['top_vendors'][:10], 1):
                f.write(f"{i}. {vendor['name']:<40} ${vendor['total']:.2f}\n")
            
            if summary.get('date_range'):
                f.write("\n" + "="*70 + "\n")
                f.write("DATE RANGE\n")
                f.write("="*70 + "\n\n")
                f.write(f"Earliest: {summary['date_range']['earliest']}\n")
                f.write(f"Latest: {summary['date_range']['latest']}\n")
        
        logger.info(f"Summary report generated: {output_path}")
        return str(output_path)
    
    def _generate_summary(self, invoices: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not invoices:
            return {
                'total_invoices': 0,
                'total_amount': 0.0,
                'average_amount': 0.0,
                'by_category': {},
                'top_vendors': [],
                'date_range': None
            }
        
        total_amount = 0.0
        category_stats = {}
        vendor_totals = {}
        dates = []
        
        for invoice in invoices:
            amount = float(invoice.get('total', 0))
            total_amount += amount
            
            category = invoice.get('category', 'other')
            if category not in category_stats:
                category_stats[category] = {'count': 0, 'total': 0.0}
            category_stats[category]['count'] += 1
            category_stats[category]['total'] += amount
            
            vendor = invoice.get('company', 'Unknown')
            vendor_totals[vendor] = vendor_totals.get(vendor, 0.0) + amount
            
            if invoice.get('date'):
                dates.append(invoice['date'])
        
        for category in category_stats:
            category_stats[category]['percentage'] = (
                category_stats[category]['count'] / len(invoices) * 100
            )
        
        top_vendors = [
            {'name': vendor, 'total': total}
            for vendor, total in sorted(vendor_totals.items(), key=lambda x: x[1], reverse=True)
        ]
        
        date_range = None
        if dates:
            date_range = {
                'earliest': min(dates),
                'latest': max(dates)
            }
        
        return {
            'total_invoices': len(invoices),
            'total_amount': round(total_amount, 2),
            'average_amount': round(total_amount / len(invoices), 2) if invoices else 0.0,
            'by_category': category_stats,
            'top_vendors': top_vendors,
            'date_range': date_range
        }
    
    def generate_all_reports(
        self,
        invoices: List[Dict[str, Any]],
        base_filename: Optional[str] = None
    ) -> Dict[str, str]:
        if not base_filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = f"report_{timestamp}"
        
        reports = {
            'json': self.generate_json_report(invoices, f"{base_filename}.json"),
            'csv': self.generate_csv_report(invoices, f"{base_filename}.csv"),
            'summary': self.generate_summary_report(invoices, f"{base_filename}.txt")
        }
        
        logger.info(f"All reports generated with base name: {base_filename}")
        return reports
