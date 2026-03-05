from typing import List, Dict, Set
from utils import handle_errors, logger

class CandidateGenerator:
    """Generates a pool of potential item candidates for a user."""

    def __init__(self, user_history: Dict[str, List[str]], item_features: Dict[str, Set[str]]):
        """
        Args:
            user_history: {user_id: [item_id1, item_id2, ...]}
            item_features: {item_id: {tag1, tag2, ...}}
        """
        self.user_history = user_history
        self.item_features = item_features
        self.global_popularity = self._calculate_popularity()

    def _calculate_popularity(self) -> Dict[str, int]:
        """Internal helper to calculate overall item popularity."""
        counts = {}
        for items in self.user_history.values():
            for item in items:
                counts[item] = counts.get(item, 0) + 1
        return counts

    @handle_errors
    def popularity_candidates(self, limit: int = 10) -> List[str]:
        """Returns the most popular items overall (good for cold starts)."""
        sorted_items = sorted(self.global_popularity.items(), key=lambda x: x[1], reverse=True)
        return [item[0] for item in sorted_items[:limit]]

    @handle_errors
    def collaborative_candidates(self, user_id: str, limit: int = 10) -> List[str]:
        """Finds items liked by users with similar taste."""
        if user_id not in self.user_history:
            return self.popularity_candidates(limit)
            
        user_items = set(self.user_history[user_id])
        similar_users = []
        
        # Simple overlap-based similarity for candidate generation
        for other_id, other_items in self.user_history.items():
            if other_id == user_id:
                continue
            overlap = len(user_items.intersection(set(other_items)))
            if overlap > 0:
                similar_users.append((other_id, overlap))
                
        similar_users.sort(key=lambda x: x[1], reverse=True)
        
        candidates = set()
        for other_id, _ in similar_users[:5]: # Look at top 5 similar users
            for item in self.user_history[other_id]:
                if item not in user_items:
                    candidates.add(item)
                    
        return list(candidates)[:limit]

    @handle_errors
    def content_based_candidates(self, user_id: str, limit: int = 10) -> List[str]:
        """Finds items similar in content to what the user has liked before."""
        if user_id not in self.user_history or not self.user_history[user_id]:
            return self.popularity_candidates(limit)
            
        user_items = self.user_history[user_id]
        user_profile_tags = set()
        for item in user_items:
            if item in self.item_features:
                user_profile_tags.update(self.item_features[item])
                
        candidates = []
        for item_id, tags in self.item_features.items():
            if item_id in user_items:
                continue
            score = len(user_profile_tags.intersection(tags))
            if score > 0:
                candidates.append((item_id, score))
                
        candidates.sort(key=lambda x: x[1], reverse=True)
        return [c[0] for c in candidates[:limit]]

    @handle_errors
    def hybrid_candidates(self, user_id: str, limit: int = 20) -> List[str]:
        """Combines multiple strategies for a diverse pool."""
        collab = self.collaborative_candidates(user_id, limit // 2)
        content = self.content_based_candidates(user_id, limit // 2)
        pop = self.popularity_candidates(limit)
        
        # Combine and remove duplicates while maintaining some order
        # Key: Exclude items already in user_history
        combined = []
        user_items = set(self.user_history.get(user_id, []))
        
        for item in (collab + content + pop):
            if item not in user_items and item not in combined:
                combined.append(item)
                
        return combined[:limit]
