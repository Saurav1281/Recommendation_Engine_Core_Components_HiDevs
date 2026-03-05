from typing import List, Dict, Any, Callable
from utils import handle_errors, logger

class RecommendationScorer:
    """Scores and ranks candidates based on weighted factors."""

    def __init__(self):
        self.scorers = [] # List of (name, function, weight)

    def add_scorer(self, name: str, func: Callable, weight: float):
        """Registers a scoring function."""
        self.scorers.append((name, func, weight))
        logger.info(f"Registered scorer: {name} (weight={weight})")

    @handle_errors
    def calculate_score(self, user_id: str, item_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Calculates total score and generates an explanation."""
        total_score = 0
        explanations = []
        
        for name, func, weight in self.scorers:
            raw_score = func(user_id, item_id, context)
            weighted_score = raw_score * weight
            total_score += weighted_score
            if raw_score > 0.5: # Only include strong signals in explanation
                explanations.append(f"{name} match")
                
        summary = "Highly Recommended" if total_score > 0.7 else "Recommended"
        explanation_str = f"{summary} based on: {', '.join(explanations) if explanations else 'General popularity'}"
        
        return {
            "item_id": item_id,
            "score": round(min(total_score, 1.0), 4),
            "explanation": explanation_str
        }

    @handle_errors
    def rank_candidates(self, user_id: str, candidates: List[str], context: Dict[str, Any], limit: int = 10) -> List[Dict[str, Any]]:
        """Scores all candidates and returns the top N."""
        scored_items = []
        for item_id in candidates:
            res = self.calculate_score(user_id, item_id, context)
            if res:
                scored_items.append(res)
                
        scored_items.sort(key=lambda x: x['score'], reverse=True)
        return scored_items[:limit]
