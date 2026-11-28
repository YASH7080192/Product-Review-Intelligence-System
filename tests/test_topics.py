from review_intelligence.data import load_demo_reviews
from review_intelligence.topics import discover_topics


def test_topic_model_assigns_each_review_and_returns_keywords():
    reviews = load_demo_reviews()
    result = discover_topics(reviews, topic_count=4)

    assert 2 <= len(result["topics"]) <= 4
    assert len(result["assignments"]) == len(reviews)
    assert result["topics"]["keywords"].str.len().gt(0).all()
    assert result["topics"]["review_count"].sum() == len(reviews)
