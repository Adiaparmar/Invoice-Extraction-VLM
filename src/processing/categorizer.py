from typing import Dict, Any, List, Optional
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class ExpenseCategorizer:
    def __init__(self):
        self.category_keywords = {
            'meals': [
                'restaurant', 'cafe', 'coffee', 'starbucks', 'mcdonald', 'kfc',
                'food', 'dining', 'pizza', 'burger', 'lunch', 'dinner', 'breakfast',
                'catering', 'bakery', 'bar', 'pub', 'bistro', 'grill', 'kitchen',
                'eatery', 'deli', 'buffet', 'canteen', 'cafeteria'
            ],
            'travel': [
                'uber', 'lyft', 'taxi', 'cab', 'airline', 'airways', 'flight',
                'hotel', 'motel', 'inn', 'resort', 'accommodation', 'lodging',
                'rental', 'car hire', 'transport', 'bus', 'train', 'metro',
                'parking', 'toll', 'fuel', 'gas station', 'petrol'
            ],
            'supplies': [
                'staples', 'office', 'depot', 'supply', 'stationery', 'paper',
                'printer', 'ink', 'toner', 'pen', 'pencil', 'notebook',
                'furniture', 'desk', 'chair', 'equipment', 'hardware',
                'tools', 'materials', 'warehouse'
            ],
            'utilities': [
                'electric', 'electricity', 'power', 'water', 'gas', 'utility',
                'internet', 'wifi', 'broadband', 'phone', 'telephone', 'mobile',
                'telecom', 'heating', 'cooling', 'sewage', 'waste'
            ],
            'services': [
                'consulting', 'consultant', 'legal', 'lawyer', 'attorney',
                'accounting', 'accountant', 'audit', 'tax', 'financial',
                'insurance', 'maintenance', 'repair', 'cleaning', 'security',
                'marketing', 'advertising', 'design', 'development', 'software'
            ],
            'retail': [
                'store', 'shop', 'market', 'supermarket', 'mall', 'retail',
                'grocery', 'convenience', 'department', 'boutique', 'outlet'
            ],
            'healthcare': [
                'hospital', 'clinic', 'medical', 'doctor', 'pharmacy', 'drug',
                'health', 'dental', 'dentist', 'vision', 'optical', 'lab'
            ],
            'entertainment': [
                'cinema', 'movie', 'theater', 'concert', 'event', 'ticket',
                'entertainment', 'recreation', 'gym', 'fitness', 'sports'
            ]
        }
        
        self.item_keywords = {
            'meals': [
                'burger', 'pizza', 'sandwich', 'salad', 'soup', 'pasta',
                'rice', 'noodles', 'chicken', 'beef', 'fish', 'seafood',
                'coffee', 'tea', 'juice', 'soda', 'water', 'drink',
                'breakfast', 'lunch', 'dinner', 'snack', 'dessert', 'cake'
            ],
            'supplies': [
                'paper', 'pen', 'pencil', 'stapler', 'folder', 'binder',
                'envelope', 'tape', 'glue', 'scissors', 'ruler', 'marker',
                'cement', 'sand', 'gravel', 'paint', 'brush', 'nail', 'screw'
            ],
            'travel': [
                'ticket', 'fare', 'toll', 'parking', 'fuel', 'gas', 'diesel'
            ]
        }
    
    def categorize(
        self,
        vendor_name: str,
        items: Optional[List[Dict[str, Any]]] = None,
        vlm_category: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Categorize an invoice using VLM suggestion first, with keyword fallback.
        
        Priority:
        1. VLM-provided category (if valid)
        2. Vendor keyword matching
        3. Item keyword matching
        4. Default to 'other'
        """
        valid_categories = {
            'meals', 'travel', 'supplies', 'utilities', 'services',
            'retail', 'healthcare', 'entertainment', 'other'
        }
        
        # Priority 1: Use VLM category if provided and valid
        if vlm_category and vlm_category.lower() in valid_categories:
            # Validate VLM category with keyword matching
            vendor_result = self._categorize_by_vendor(vendor_name.lower() if vendor_name else "")
            
            # If VLM category matches vendor keywords, high confidence
            if vendor_result['category'] == vlm_category.lower():
                return {
                    'category': vlm_category.lower(),
                    'confidence': 'high',
                    'source': 'vlm+vendor',
                    'matched_keywords': vendor_result.get('matched_keywords', [])
                }
            
            # VLM category is valid but doesn't match keywords - medium confidence
            return {
                'category': vlm_category.lower(),
                'confidence': 'medium',
                'source': 'vlm',
                'matched_keywords': []
            }
        
        # Priority 2: Vendor keyword matching
        vendor_lower = vendor_name.lower() if vendor_name else ""
        vendor_category = self._categorize_by_vendor(vendor_lower)
        
        if vendor_category['category'] != 'other':
            return vendor_category
        
        # Priority 3: Item keyword matching
        if items:
            item_category = self._categorize_by_items(items)
            if item_category != 'other':
                return {
                    'category': item_category,
                    'confidence': 'medium',
                    'source': 'items',
                    'matched_keywords': []
                }
        
        # Priority 4: Default to 'other'
        return {
            'category': 'other',
            'confidence': 'low',
            'source': 'default',
            'matched_keywords': []
        }
    
    def _categorize_by_vendor(self, vendor_name: str) -> Dict[str, Any]:
        if not vendor_name:
            return {
                'category': 'other',
                'confidence': 'none',
                'source': 'default',
                'matched_keywords': []
            }
        
        matched_categories = {}
        
        for category, keywords in self.category_keywords.items():
            matches = [kw for kw in keywords if kw in vendor_name]
            if matches:
                matched_categories[category] = matches
        
        if not matched_categories:
            return {
                'category': 'other',
                'confidence': 'low',
                'source': 'vendor',
                'matched_keywords': []
            }
        
        if len(matched_categories) == 1:
            category = list(matched_categories.keys())[0]
            return {
                'category': category,
                'confidence': 'high',
                'source': 'vendor',
                'matched_keywords': matched_categories[category]
            }
        
        category_scores = {cat: len(kws) for cat, kws in matched_categories.items()}
        best_category = max(category_scores, key=category_scores.get)
        
        return {
            'category': best_category,
            'confidence': 'medium',
            'source': 'vendor',
            'matched_keywords': matched_categories[best_category]
        }
    
    def _categorize_by_items(self, items: List[Dict[str, Any]]) -> str:
        if not items:
            return 'other'
        
        category_counts = {}
        
        for item in items:
            item_name = str(item.get('name', '')).lower()
            
            for category, keywords in self.item_keywords.items():
                if any(kw in item_name for kw in keywords):
                    category_counts[category] = category_counts.get(category, 0) + 1
        
        if not category_counts:
            return 'other'
        
        return max(category_counts, key=category_counts.get)
    
    def categorize_batch(
        self,
        invoices: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        categorized = []
        
        for invoice in invoices:
            vendor = invoice.get('company', '')
            items = invoice.get('items', [])
            vlm_category = invoice.get('category')  # Get VLM-suggested category
            
            category_result = self.categorize(vendor, items, vlm_category)
            
            categorized.append({
                **invoice,
                'category': category_result['category'],
                'category_confidence': category_result['confidence'],
                'category_source': category_result['source'],
                'category_keywords': category_result.get('matched_keywords', [])
            })
        
        return categorized
    
    def get_category_summary(self, invoices: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not invoices:
            return {
                'total_invoices': 0,
                'categories': {},
                'uncategorized': 0
            }
        
        category_counts = {}
        category_totals = {}
        uncategorized = 0
        
        for invoice in invoices:
            category = invoice.get('category', 'other')
            total = float(invoice.get('total', 0))
            
            if category == 'other':
                uncategorized += 1
            
            category_counts[category] = category_counts.get(category, 0) + 1
            category_totals[category] = category_totals.get(category, 0.0) + total
        
        categories = {}
        for cat in category_counts:
            categories[cat] = {
                'count': category_counts[cat],
                'total_amount': round(category_totals[cat], 2),
                'percentage': round((category_counts[cat] / len(invoices)) * 100, 1)
            }
        
        return {
            'total_invoices': len(invoices),
            'categories': categories,
            'uncategorized': uncategorized,
            'uncategorized_percentage': round((uncategorized / len(invoices)) * 100, 1) if len(invoices) > 0 else 0
        }
