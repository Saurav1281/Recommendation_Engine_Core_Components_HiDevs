import math
from typing import List, Dict, Any, Set
from utils import handle_errors, logger

class RecommendationEvaluator:
    """Evaluates recommendation quality using standard IR metrics."""

    @staticmethod
    @handle_errors
    def precision_at_k(recommendations: List[any], relevant_items: Set[any], k: int) -> float:
        """Percentage of recommended items in top-k that are actually relevant."""
        if not recommendations or not relevant_items or k <= 0:
            return 0.0
        
        top_k = recommendations[:k]
        hits = len([item for item in top_k if item in relevant_items])
        return hits / k

    @staticmethod
    @handle_errors
    def recall_at_k(recommendations: List[any], relevant_items: Set[any], k: int) -> float:
        """Percentage of total relevant items found in the top-k recommendations."""
        if not recommendations or not relevant_items or k <= 0:
            return 0.0
            
        top_k = recommendations[:k]
        hits = len([item for item in top_k if item in relevant_items])
        return hits / len(relevant_items)

    @staticmethod
    @handle_errors
    def ndcg_at_k(recommendations: List[any], relevant_items: Set[any], k: int) -> float:
        """Normalized Discounted Cumulative Gain at rank K."""
        if not recommendations or not relevant_items or k <= 0:
            return 0.0
            
        dcg = 0.0
        for i, item in enumerate(recommendations[:k]):
            if item in relevant_items:
                # Using binary relevance: 1 if relevant, 0 otherwise
                dcg += 1.0 / math.log2(i + 2)
                
        # Ideal DCG (all top positions are relevant)
        idcg = 0.0
        for i in range(min(len(relevant_items), k)):
            idcg += 1.0 / math.log2(i + 2)
            
        return dcg / idcg if idcg > 0 else 0.0

    @handle_errors
    def evaluate_all(self, recommendations_dict: Dict[str, List[Any]], ground_truth_dict: Dict[str, Set[Any]], k: int = 5) -> Dict[str, float]:
        """Calculates average metrics across all users."""
        total_p = 0.0
        total_r = 0.0
        total_ndcg = 0.0
        count = 0
        
        for user_id, ground_truth in ground_truth_dict.items():
            if user_id not in recommendations_dict:
                continue
                
            recs = recommendations_dict[user_id]
            total_p += self.precision_at_k(recs, ground_truth, k)
            total_r += self.recall_at_k(recs, ground_truth, k)
            total_ndcg += self.ndcg_at_k(recs, ground_truth, k)
            count += 1
            
        if count == 0:
            return {"Precision@K": 0.0, "Recall@K": 0.0, "NDCG@K": 0.0}
            
        return {
            f"Avg Precision@{k}": round(total_p / count, 4),
            f"Avg Recall@{k}": round(total_r / count, 4),
            f"Avg NDCG@{k}": round(total_ndcg / count, 4)
        }

if __name__ == "__main__":
    # Internal Unit Test
    evaluator = RecommendationEvaluator()
    recs = ["item1", "item2", "item3", "item4", "item5"]
    truth = {"item1", "item3", "item7"}
    
    print(f"P@3: {evaluator.precision_at_k(recs, truth, 3)}")
    print(f"R@3: {evaluator.recall_at_k(recs, truth, 3)}")
    print(f"NDCG@3: {evaluator.ndcg_at_k(recs, truth, 3)}")
