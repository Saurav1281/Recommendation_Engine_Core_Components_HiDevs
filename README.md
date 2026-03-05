# Recommendation Engine Core Components

A modular, high-performance recommendation engine built with Python.

## Overview

This project implements the foundational components of a recommendation system, focusing on modularity, robust error handling, and industry-standard evaluation metrics.

## Key Components

### 1. Similarity Calculator (`similarity.py`)
Provides core distance and correlation metrics:
- **Cosine Similarity**: For numerical vector comparisons.
- **Jaccard Similarity**: For set-based comparisons (e.g., skill sets, genre tags).
- **Pearson Correlation**: For comparing user/item rating patterns.

### 2. Candidate Generator (`candidate_gen.py`)
Implements multiple retrieval strategies to find potential items:
- **Collaborative Filtering**: Finds items liked by similar users.
- **Content-Based Filtering**: Matches items to a user's previous preference tags.
- **Popularity Fallback**: Ensures "Cold Start" users receive valid recommendations.
- **Hybrid Strategy**: Combines results for diversity.

### 3. Scorer & Ranker (`scorer.py`)
Applies business logic to rank the candidate pool:
- **Weighted Multi-Factor Scoring**: Combine genre match, popularity, and recency.
- **Explainable AI**: Each recommendation includes an explanation (e.g., "Recommended based on GenreMatch").

### 4. Evaluator (`evaluator.py`)
Measures system performance using standard metrics:
- **Precision@K**
- **Recall@K**
- **NDCG@K** (Normalized Discounted Cumulative Gain)

### 5. Utilities (`utils.py`)
- **Robust Error Handling**: `@handle_errors` decorators ensure the system never crashes on bad input.
- **Professional Logging**: execution logs are stored in `recommendation_engine.log`.

## Usage

Run the integration test to see all components working together:

```bash
python test.py
```

## Excellence Standards
- **Modular Design**: Each component is a standalone class.
- **Type Hinting**: Full Python 3.10+ type hinting for better DX.
- **Edge Case Resilience**: Handles zero-division, empty historical data, and new users gracefully.
