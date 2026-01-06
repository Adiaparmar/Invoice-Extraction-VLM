from fuzzywuzzy import fuzz
from typing import Dict, Any, Optional


class FuzzyMatcher:
    def __init__(self, threshold: int = 80):
        self.threshold = threshold
    
    def match(self, str1: str, str2: str) -> float:
        if not str1 or not str2:
            return 0.0
        
        str1_clean = str(str1).lower().strip()
        str2_clean = str(str2).lower().strip()
        
        return fuzz.ratio(str1_clean, str2_clean)
    
    def partial_match(self, str1: str, str2: str) -> float:
        if not str1 or not str2:
            return 0.0
        
        str1_clean = str(str1).lower().strip()
        str2_clean = str(str2).lower().strip()
        
        return fuzz.partial_ratio(str1_clean, str2_clean)
    
    def token_match(self, str1: str, str2: str) -> float:
        if not str1 or not str2:
            return 0.0
        
        str1_clean = str(str1).lower().strip()
        str2_clean = str(str2).lower().strip()
        
        return fuzz.token_sort_ratio(str1_clean, str2_clean)
    
    def is_match(self, str1: str, str2: str, use_partial: bool = False) -> bool:
        if use_partial:
            score = self.partial_match(str1, str2)
        else:
            score = self.match(str1, str2)
        
        return score >= self.threshold
    
    def best_match(self, str1: str, str2: str) -> Dict[str, Any]:
        exact = self.match(str1, str2)
        partial = self.partial_match(str1, str2)
        token = self.token_match(str1, str2)
        
        best_score = max(exact, partial, token)
        
        return {
            'exact_score': exact,
            'partial_score': partial,
            'token_score': token,
            'best_score': best_score,
            'is_match': best_score >= self.threshold
        }
