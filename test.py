from similarity import SimilarityCalculator
from candidate_gen import CandidateGenerator
from scorer import RecommendationScorer
from evaluator import RecommendationEvaluator
from utils import logger

def run_integration_test():
    logger.info("--- STARTING RECOMMENDATION ENGINE INTEGRATION TEST ---")

    # 1. Setup Mock Data
    users = {
        "user_1": ["movie_A", "movie_B"],      # Likes Action/Adventure/Thriller
        "user_2": ["movie_B", "movie_C"],      # Likes Action/Comedy/Adventure
        "user_3": ["movie_X", "movie_Y"],      # Likes Sci-Fi
        "user_4": []                            # Cold Start
    }
    
    items = {
        "movie_A": {"Action", "Thriller"},
        "movie_B": {"Action", "Adventure"},
        "movie_C": {"Comedy", "Adventure"},
        "movie_D": {"Action", "Combat"},
        "movie_X": {"Sci-Fi", "Space"},
        "movie_Y": {"Sci-Fi", "Cyberpunk"},
        "movie_Z": {"Sci-Fi", "Action"}
    }
    
    # Ground truth for evaluation (simulating what users actually liked later)
    # user_1 previously liked Action movies, so movie_D and movie_Z are relevant.
    ground_truth = {
        "user_1": {"movie_D", "movie_Z"},
        "user_4": {"movie_A"}
    }

    # 2. Initialize Components
    sc = SimilarityCalculator()
    gen = CandidateGenerator(users, items)
    scorer = RecommendationScorer()
    evaluator = RecommendationEvaluator()

    # 3. Configure Scorer with Weighted Factors
    # Factor A: Genre similarity (Content-based)
    def genre_scorer(uid, iid, ctx):
        u_items = users.get(uid, [])
        if not u_items: return 0.5 # Default for cold start
        
        user_tags = set()
        for u_item in u_items:
            user_tags.update(items.get(u_item, set()))
            
        item_tags = items.get(iid, set())
        # Calculate content match score
        return sc.jaccard_similarity(user_tags, item_tags)

    # Factor B: Popularity
    def popularity_scorer(uid, iid, ctx):
        pop_counts = gen.global_popularity
        if not pop_counts: return 0
        max_pop = max(pop_counts.values())
        return pop_counts.get(iid, 0) / max_pop

    scorer.add_scorer("GenreMatch", genre_scorer, weight=0.8)
    scorer.add_scorer("Popularity", popularity_scorer, weight=0.2)

    # 4. Generate & Rank for User 1
    target_user = "user_1"
    candidates = gen.hybrid_candidates(target_user)
    recommendations = scorer.rank_candidates(target_user, candidates, {})
    
    print(f"\n[Recommendations for {target_user}]")
    for r in recommendations:
        print(f"- {r['item_id']}: Score {r['score']} | {r['explanation']}")

    # 5. Evaluate
    rec_results = {target_user: [r['item_id'] for r in recommendations]}
    metrics = evaluator.evaluate_all(rec_results, ground_truth, k=3)
    
    print("\n[Evaluation Metrics (k=3)]")
    for m, val in metrics.items():
        print(f"- {m}: {val}")

    logger.info("--- INTEGRATION TEST COMPLETE ---")

if __name__ == "__main__":
    run_integration_test()
