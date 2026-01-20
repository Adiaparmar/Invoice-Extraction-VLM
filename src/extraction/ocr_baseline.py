import os
import re
from typing import Dict, Any, List, Tuple
from pathlib import Path

os.environ['DISABLE_MODEL_SOURCE_CHECK'] = 'True'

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
            'date': [
                r'(?:date|invoice date|bill date)[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
                r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            ],
            'total': [
                r'(?:total|grand total|amount due|balance)[:\s]*(?:RM|rm|\$|USD|usd)?\s*(\d+[.,]\d{2})',
                r'(?:total|grand total)[:\s]*(\d+[.,]\d{2})',
                r'total[:\s]*(\d+[.,]\d{2})',
            ],
            'tax': [
                r'(?:tax|gst|vat|sales tax)[:\s]*(?:RM|rm|\$|USD|usd)?\s*(\d+[.,]\d{2})',
                r'(?:tax|gst)[:\s]*(\d+[.,]\d{2})',
            ],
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
            extracted_fields = self._extract_fields(full_text, text_lines)
            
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
    
    def _extract_fields(self, text: str, text_lines: list) -> Dict[str, Any]:
        extracted = {}
        
        # Try multiple patterns for each field
        for field, patterns in self.patterns.items():
            extracted[field] = None
            if isinstance(patterns, list):
                for pattern in patterns:
                    match = re.search(pattern, text, re.IGNORECASE)
                    if match:
                        value = match.group(1) if match.groups() else match.group(0)
                        extracted[field] = value.strip()
                        break
            else:
                match = re.search(patterns, text, re.IGNORECASE)
                if match:
                    value = match.group(1) if match.groups() else match.group(0)
                    extracted[field] = value.strip()
        
        # Extract company (first few lines)
        extracted['company'] = self._extract_company(text_lines)
        
        # Extract address (more flexible)
        extracted['address'] = self._extract_address(text, text_lines)
        
        return extracted
    
    def _extract_company(self, text_lines: list) -> str:
        """Extract company name from first few lines"""
        if not text_lines:
            return None
        
        # Usually company name is in first 1-3 lines
        # Skip very short lines (likely headers/numbers)
        for line in text_lines[:5]:
            line = line.strip()
            if len(line) > 5 and not line.replace(' ', '').isdigit():
                # Skip lines that are just dates or numbers
                if not re.match(r'^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$', line):
                    return line
        
        return text_lines[0].strip() if text_lines else None
    
    def _extract_address(self, text: str, text_lines: list) -> str:
        """Extract address with multiple strategies"""
        
        # Strategy 1: Look for common address patterns
        address_patterns = [
            # Pattern with street types
            r'(\d+[^,\n]*(?:street|st|avenue|ave|road|rd|drive|dr|lane|ln|boulevard|blvd|jalan|jln)[^,\n]*(?:,\s*[^,\n]+){0,3})',
            # Pattern with postal code
            r'([^,\n]*\d{5}[^,\n]*)',
            # Pattern with city/state
            r'([^,\n]*(?:kuala lumpur|kl|selangor|penang|johor)[^,\n]*)',
            # General multi-line address (lines 2-5 often contain address)
            r'([A-Z0-9][^,\n]{10,}(?:,\s*[^,\n]+){1,3})',
        ]
        
        for pattern in address_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                address = match.group(1).strip()
                # Clean up the address
                address = re.sub(r'\s+', ' ', address)
                if len(address) > 15:  # Reasonable address length
                    return address
        
        # Strategy 2: Combine lines 2-4 (often address location)
        if len(text_lines) >= 4:
            potential_address = ' '.join(text_lines[1:4])
            # Check if it looks like an address (has numbers and reasonable length)
            if re.search(r'\d', potential_address) and len(potential_address) > 15:
                return potential_address.strip()
        
        return None
