import re
from typing import Dict, Any, List, Tuple
from pathlib import Path
from paddleocr import PaddleOCR

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class OCRBaseline:
    def __init__(self, lang: str = 'en'):
        self.ocr = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            lang=lang
        )
        
        self.patterns = {
            'date': r'\d{2}[/-]\d{2}[/-]\d{4}',
            'total': r'(?:total|amount|sum)[:\s]*\$?\s*(\d+[.,]\d{2})',
            'tax': r'(?:tax|gst|vat)[:\s]*\$?\s*(\d+[.,]\d{2})',
            'invoice_number': r'(?:invoice|inv|receipt)[#:\s]*([A-Z0-9]+)',
        }
    
    def extract(self, image_path: str) -> Dict[str, Any]:
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        try:
            result = self.ocr.predict(image_path)
            
            if not result or len(result) == 0:
                logger.warning(f"No text detected in {image_path}")
                return {
                    "full_text": "",
                    "extracted_fields": {},
                    "bounding_boxes": [],
                    "success": False
                }
            
            text_lines = []
            bounding_boxes = []
            
            ocr_result = result[0]
            
            rec_texts = ocr_result.get('rec_texts', []) if isinstance(ocr_result, dict) else []
            rec_scores = ocr_result.get('rec_scores', []) if isinstance(ocr_result, dict) else []
            rec_boxes = ocr_result.get('rec_boxes', []) if isinstance(ocr_result, dict) else []
            
            for i, text in enumerate(rec_texts):
                text_lines.append(text)
                bbox = rec_boxes[i].tolist() if i < len(rec_boxes) and hasattr(rec_boxes[i], 'tolist') else []
                score = float(rec_scores[i]) if i < len(rec_scores) else 1.0
                
                bounding_boxes.append({
                    "text": text,
                    "bbox": bbox,
                    "confidence": score
                })
            
            full_text = ' '.join(text_lines)
            extracted_fields = self._extract_fields(full_text)
            
            return {
                "full_text": full_text,
                "extracted_fields": extracted_fields,
                "bounding_boxes": bounding_boxes,
                "success": True
            }
        
        except Exception as e:
            logger.error(f"OCR extraction failed: {str(e)}")
            return {
                "full_text": "",
                "extracted_fields": {},
                "bounding_boxes": [],
                "error": str(e),
                "success": False
            }
    
    def _extract_fields(self, text: str) -> Dict[str, Any]:
        extracted = {}
        
        for field, pattern in self.patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                extracted[field] = match.group(1) if match.groups() else match.group(0)
            else:
                extracted[field] = None
        
        extracted['company'] = self._extract_company(text)
        extracted['address'] = self._extract_address(text)
        
        return extracted
    
    def _extract_company(self, text: str) -> str:
        lines = text.split('\n')
        if lines:
            return lines[0].strip()
        return None
    
    def _extract_address(self, text: str) -> str:
        address_pattern = r'\d+\s+[\w\s]+(?:street|st|avenue|ave|road|rd|drive|dr|lane|ln|boulevard|blvd)[,\s]+[\w\s]+,?\s*[A-Z]{2}\s*\d{5}'
        match = re.search(address_pattern, text, re.IGNORECASE)
        return match.group(0) if match else None
