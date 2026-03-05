import math
from typing import List, Set, Dict, Union
from utils import handle_errors, logger

class SimilarityCalculator:
    """A collection of similarity metrics for recommendation systems."""

    @staticmethod
    @handle_errors
    def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """Calculates cosine similarity between two numerical vectors."""
        if not vec1 or not vec2 or len(vec1) != len(vec2):
            return 0.0
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(b * b for b in vec2))
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
            
        return dot_product / (magnitude1 * magnitude2)

    @staticmethod
    @handle_errors
    def jaccard_similarity(set1: Set[any], set2: Set[any]) -> float:
        """Calculates Jaccard similarity between two sets (e.g., skills, tags)."""
        if not set1 or not set2:
            return 0.0
            
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        
        return intersection / union if union != 0 else 0.0

    @staticmethod
    @handle_errors
    def pearson_correlation(ratings1: Dict[any, float], ratings2: Dict[any, float]) -> float:
        """Calculates Pearson correlation between two rating dictionaries."""
        common_items = [item for item in ratings1 if item in ratings2]
        n = len(common_items)
        
        if n == 0:
            return 0.0
            
        # Extract ratings for common items
        r1 = [ratings1[i] for i in common_items]
        r2 = [ratings2[i] for i in common_items]
        
        # Means
        mu1 = sum(r1) / n
        mu2 = sum(r2) / n
        
        # Numerator and Denominator
        numerator = sum((r1[i] - mu1) * (r2[i] - mu2) for i in range(n))
        sum_sq1 = sum((r1[i] - mu1)**2 for i in range(n))
        sum_sq2 = sum((r2[i] - mu2)**2 for i in range(n))
        
        denominator = math.sqrt(sum_sq1 * sum_sq2)
        
        if denominator == 0:
            return 0.0
            
        return numerator / denominator

if __name__ == "__main__":
    # Internal Unit Tests
    calc = SimilarityCalculator()
    v1, v2 = [1, 2, 3], [4, 5, 6]
    print(f"Cosine: {calc.cosine_similarity(v1, v2)}")
    
    s1, s2 = {"python", "ai", "coding"}, {"python", "ai", "web"}
    print(f"Jaccard: {calc.jaccard_similarity(s1, s2)}")
    
    rt1 = {"movie1": 5, "movie2": 3, "movie3": 4}
    rt2 = {"movie1": 4, "movie2": 2, "movie4": 5}
    print(f"Pearson: {calc.pearson_correlation(rt1, rt2)}")
