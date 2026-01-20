from typing import Dict, Any, List, Optional
from src.validation.fuzzy_matcher import FuzzyMatcher
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class ValidationLayer:
    def __init__(self, confidence_threshold: int = 80):
        self.threshold = confidence_threshold
        self.fuzzy_matcher = FuzzyMatcher(threshold=confidence_threshold)
    
    def validate_field(
        self,
        field_name: str,
        # vlm_value: Any,
        ground_truth: Any,
        ocr_value: Optional[Any] = None
    ) -> Dict[str, Any]:
        # vlm_str = str(vlm_value) if vlm_value is not None else ""
        gt_str = str(ground_truth) if ground_truth is not None else ""
        ocr_str = str(ocr_value) if ocr_value is not None else ""
        
        result = {
            'field': field_name,
            # 'vlm_value': vlm_value,
            'ground_truth': ground_truth,
            'ocr_value': ocr_value,
            'gt_similarity': 0.0,
            'ocr_similarity': 0.0,
            'is_hallucination': False,
            'confidence': 'unknown',
            'status': 'unknown'
        }
        
        # if not vlm_str:
        #     result['status'] = 'missing'
        #     result['confidence'] = 'low'
        #     return result
        
        gt_match = self.fuzzy_matcher.best_match(ocr_str, gt_str)
        result['gt_similarity'] = gt_match['best_score']
        
        # if ocr_str:
        #     ocr_match = self.fuzzy_matcher.best_match(vlm_str, ocr_str)
        #     result['ocr_similarity'] = ocr_match['best_score']
        
        if result['gt_similarity'] >= self.threshold:
            result['status'] = 'correct'
            result['confidence'] = 'high'
        elif result['gt_similarity'] >= self.threshold * 0.7:
            result['status'] = 'partial'
            result['confidence'] = 'medium'
        else:
            result['status'] = 'incorrect'
            result['confidence'] = 'low'
            
            if ocr_str and result['ocr_similarity'] < self.threshold * 0.5:
                result['is_hallucination'] = True
        
        return result
    
    def validate_extraction(
        self,
        # vlm_output: Dict[str, Any],
        ground_truth: Dict[str, Any],
        ocr_output: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        fields_to_validate = ['company', 'date', 'total', 'tax', 'address']
        
        validation_results = {}
        for field in fields_to_validate:
            # vlm_val = vlm_output.get(field)
            gt_val = ground_truth.get(field)
            ocr_val = ocr_output.get(field) if ocr_output else None
            
            validation_results[field] = self.validate_field(
                # field, vlm_val, gt_val, ocr_val
                field, gt_val, ocr_val
            )
        
        total_fields = len(validation_results)
        correct_fields = sum(1 for r in validation_results.values() if r['status'] == 'correct')
        hallucinations = sum(1 for r in validation_results.values() if r['is_hallucination'])
        
        avg_similarity = sum(r['gt_similarity'] for r in validation_results.values()) / total_fields
        
        return {
            'field_results': validation_results,
            'summary': {
                'total_fields': total_fields,
                'correct_fields': correct_fields,
                'accuracy': (correct_fields / total_fields * 100) if total_fields > 0 else 0,
                'hallucinations': hallucinations,
                'avg_similarity': avg_similarity
            }
        }
    
    def cross_validate_vlms(
        self,
        vlm_outputs: List[Dict[str, Any]],
        ground_truth: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if not vlm_outputs or len(vlm_outputs) < 2:
            return {'error': 'Need at least 2 VLM outputs for cross-validation'}
        
        fields = set()
        for output in vlm_outputs:
            if isinstance(output, dict) and 'data' in output:
                fields.update(output['data'].keys())
            elif isinstance(output, dict):
                fields.update(output.keys())
        
        consensus = {}
        
        for field in fields:
            values = []
            for output in vlm_outputs:
                data = output.get('data', output) if isinstance(output, dict) else {}
                val = data.get(field)
                if val is not None:
                    values.append(str(val))
            
            if not values:
                consensus[field] = {
                    'agreement': 'none',
                    'values': [],
                    'consensus_value': None
                }
                continue
            
            unique_values = list(set(values))
            
            if len(unique_values) == 1:
                consensus[field] = {
                    'agreement': 'full',
                    'values': values,
                    'consensus_value': values[0],
                    'confidence': 'high'
                }
            elif len(unique_values) == len(values):
                consensus[field] = {
                    'agreement': 'none',
                    'values': values,
                    'consensus_value': None,
                    'confidence': 'low'
                }
            else:
                value_counts = {v: values.count(v) for v in unique_values}
                majority_value = max(value_counts, key=value_counts.get)
                majority_count = value_counts[majority_value]
                
                consensus[field] = {
                    'agreement': 'partial',
                    'values': values,
                    'consensus_value': majority_value,
                    'majority_count': majority_count,
                    'total_count': len(values),
                    'confidence': 'medium' if majority_count > len(values) / 2 else 'low'
                }
        
        if ground_truth:
            for field, cons in consensus.items():
                if cons['consensus_value'] and field in ground_truth:
                    gt_val = str(ground_truth[field])
                    match = self.fuzzy_matcher.best_match(cons['consensus_value'], gt_val)
                    cons['gt_similarity'] = match['best_score']
                    cons['gt_match'] = match['is_match']
        
        return {
            'consensus': consensus,
            'num_vlms': len(vlm_outputs),
            'fields_analyzed': len(fields)
        }
