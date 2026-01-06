import re
from typing import Dict, Any, List, Optional, Tuple
from src.validation.fuzzy_matcher import FuzzyMatcher
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class TableDetector:
    def __init__(self, fuzzy_threshold: int = 80):
        self.fuzzy_matcher = FuzzyMatcher(threshold=fuzzy_threshold)
    
    def extract_line_items(
        self,
        vlm_output: Dict[str, Any],
        ocr_result: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        vlm_items = vlm_output.get('items', [])
        
        if not vlm_items:
            logger.warning("No items found in VLM output")
            return {
                'items': [],
                'calculated_total': 0.0,
                'invoice_total': self._parse_price(vlm_output.get('total')),
                'totals_match': False,
                'item_count': 0,
                'confidence': 'none',
                'source': 'none'
            }
        
        validated_items = []
        for item in vlm_items:
            validated_item = self._validate_item(item)
            if validated_item:
                validated_items.append(validated_item)
        
        calculated_total = sum(item['total'] for item in validated_items)
        invoice_total = self._parse_price(vlm_output.get('total'))
        
        totals_match = abs(calculated_total - invoice_total) < 0.01 if invoice_total else False
        
        confidence = self._calculate_confidence(
            validated_items,
            totals_match,
            ocr_result
        )
        
        return {
            'items': validated_items,
            'calculated_total': round(calculated_total, 2),
            'invoice_total': invoice_total,
            'totals_match': totals_match,
            'item_count': len(validated_items),
            'confidence': confidence,
            'source': 'vlm',
            'validation': {
                'total_difference': abs(calculated_total - invoice_total) if invoice_total else None,
                'all_items_valid': all(item.get('valid', True) for item in validated_items)
            }
        }
    
    def _validate_item(self, item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            name = str(item.get('name', '')).strip()
            if not name:
                return None
            
            quantity = self._parse_number(item.get('quantity', 1))
            unit_price = self._parse_price(item.get('unit_price', 0))
            total = self._parse_price(item.get('total', 0))
            
            if total == 0 and unit_price > 0:
                total = quantity * unit_price
            elif unit_price == 0 and total > 0 and quantity > 0:
                unit_price = total / quantity
            
            expected_total = quantity * unit_price
            total_matches = abs(total - expected_total) < 0.01
            
            return {
                'name': name,
                'quantity': quantity,
                'unit_price': round(unit_price, 2),
                'total': round(total, 2),
                'valid': total_matches,
                'calculated_total': round(expected_total, 2)
            }
        
        except Exception as e:
            logger.error(f"Error validating item: {str(e)}")
            return None
    
    def _parse_price(self, price_str: Any) -> float:
        if price_str is None:
            return 0.0
        
        if isinstance(price_str, (int, float)):
            return float(price_str)
        
        cleaned = re.sub(r'[^\d.]', '', str(price_str))
        
        try:
            return float(cleaned) if cleaned else 0.0
        except ValueError:
            return 0.0
    
    def _parse_number(self, num: Any) -> float:
        if num is None:
            return 1.0
        
        if isinstance(num, (int, float)):
            return float(num)
        
        cleaned = re.sub(r'[^\d.]', '', str(num))
        
        try:
            return float(cleaned) if cleaned else 1.0
        except ValueError:
            return 1.0
    
    def _calculate_confidence(
        self,
        items: List[Dict[str, Any]],
        totals_match: bool,
        ocr_result: Optional[Dict[str, Any]]
    ) -> str:
        if not items:
            return 'none'
        
        if totals_match and all(item.get('valid', True) for item in items):
            return 'high'
        
        if totals_match or len(items) > 0:
            return 'medium'
        
        return 'low'
    
    def extract_from_ocr(self, bounding_boxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not bounding_boxes:
            return []
        
        rows = self._detect_rows(bounding_boxes)
        
        table_rows = self._identify_table_region(rows)
        
        items = []
        for row in table_rows:
            item = self._parse_row(row)
            if item:
                items.append(item)
        
        return items
    
    def _detect_rows(self, bounding_boxes: List[Dict[str, Any]], y_threshold: int = 10) -> List[List[Dict]]:
        if not bounding_boxes:
            return []
        
        sorted_boxes = sorted(bounding_boxes, key=lambda b: b['bbox'][1] if isinstance(b['bbox'], list) else 0)
        
        rows = []
        current_row = []
        
        for box in sorted_boxes:
            if not isinstance(box.get('bbox'), list) or len(box['bbox']) < 2:
                continue
            
            if not current_row:
                current_row.append(box)
            else:
                y_diff = abs(box['bbox'][1] - current_row[0]['bbox'][1])
                
                if y_diff < y_threshold:
                    current_row.append(box)
                else:
                    if current_row:
                        rows.append(current_row)
                    current_row = [box]
        
        if current_row:
            rows.append(current_row)
        
        return rows
    
    def _identify_table_region(self, rows: List[List[Dict]]) -> List[List[Dict]]:
        table_keywords = ['item', 'description', 'qty', 'quantity', 'price', 'amount', 'total']
        footer_keywords = ['subtotal', 'tax', 'total', 'grand total', 'balance']
        
        start_idx = None
        end_idx = None
        
        for i, row in enumerate(rows):
            row_text = ' '.join([box['text'].lower() for box in row])
            
            if start_idx is None:
                if any(keyword in row_text for keyword in table_keywords):
                    start_idx = i + 1
            
            if start_idx is not None and end_idx is None:
                if any(keyword in row_text for keyword in footer_keywords):
                    end_idx = i
                    break
        
        if start_idx is None:
            return []
        
        if end_idx is None:
            end_idx = len(rows)
        
        return rows[start_idx:end_idx]
    
    def _parse_row(self, row_boxes: List[Dict]) -> Optional[Dict[str, Any]]:
        if not row_boxes:
            return None
        
        sorted_boxes = sorted(row_boxes, key=lambda b: b['bbox'][0] if isinstance(b['bbox'], list) else 0)
        
        if len(sorted_boxes) < 2:
            return None
        
        name = sorted_boxes[0]['text']
        
        quantity = 1.0
        unit_price = 0.0
        total = 0.0
        
        if len(sorted_boxes) >= 4:
            quantity = self._parse_number(sorted_boxes[1]['text'])
            unit_price = self._parse_price(sorted_boxes[2]['text'])
            total = self._parse_price(sorted_boxes[3]['text'])
        elif len(sorted_boxes) == 3:
            quantity = self._parse_number(sorted_boxes[1]['text'])
            total = self._parse_price(sorted_boxes[2]['text'])
            unit_price = total / quantity if quantity > 0 else total
        elif len(sorted_boxes) == 2:
            total = self._parse_price(sorted_boxes[1]['text'])
            unit_price = total
        
        if not name or total == 0:
            return None
        
        return {
            'name': name,
            'quantity': quantity,
            'unit_price': round(unit_price, 2),
            'total': round(total, 2),
            'source': 'ocr'
        }
