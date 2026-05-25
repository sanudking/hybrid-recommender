import pandas as pd

from src.model.hybrid_model import HybridRecommender


class FakeContentRecommender:
    def __init__(self, item_df):
        self.df = item_df.reset_index(drop=True)

    def recommend(self, title, top_n=10):
        return [
            {"title": "Interstellar", "content_score": 0.92},
            {"title": "Arrival", "content_score": 0.84},
        ][:top_n]

    def explain_similarity(self, source_title, candidate_title, top_n=5):
        return [{"term": "semantic_similarity", "score": 0.92}]


def test_hybrid_recommendations_include_xai_metadata():
    item_df = pd.DataFrame(
        {
            "title": ["Inception", "Interstellar", "Arrival"],
            "description": ["Sci-fi thriller", "Space epic", "First contact drama"],
            "category": ["Movies", "Movies", "Movies"],
            "rating": [4.8, 4.7, 4.5],
            "review_count": [250, 180, 120],
            "avg_sentiment": [0.7, 0.8, 0.6],
            "combined": ["Inception Sci-fi thriller Movies", "Interstellar Space epic Movies", "Arrival First contact drama Movies"],
        }
    )

    hybrid = HybridRecommender(FakeContentRecommender(item_df), None, item_df=item_df)
    recs = hybrid.recommend("Inception", top_n=2, explain=True)

    assert recs
    first = recs[0]
    assert 0.0 <= first["confidence_score"] <= 1.0
    assert first["recommended_because"]
    assert first["similarity_badges"]
    assert "explanation" in first
    assert "confidence_score" in first["explanation"]
    assert "recommended_because" in first["explanation"]
    assert "contribution_breakdown" in first["explanation"]
