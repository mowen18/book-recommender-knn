import numpy as np
import pandas as pd

from src.recommender import (
    item_similarity,
    mean_absolute_error,
    mean_absolute_error_item_based,
    pearson_similarity,
    predict_ratings_item_based,
    recommend_books,
    recommend_books_item_based,
    top_k_similar_items,
)


def test_similarity_with_no_overlap_returns_zero():
    user_a = pd.Series({"Book A": 5, "Book B": np.nan})
    user_b = pd.Series({"Book A": np.nan, "Book B": 4})

    assert pearson_similarity(user_a, user_b) == 0.0


def test_recommendations_exclude_already_rated_books():
    ratings = pd.DataFrame(
        {
            "Book A": [5, 4, 1],
            "Book B": [np.nan, 5, 2],
            "Book C": [3, 4, 5],
        },
        index=["Alice", "Ben", "Chloe"],
    )

    recommendations = recommend_books(ratings, "Alice", k=2, n=3)

    assert "Book A" not in recommendations.index
    assert "Book C" not in recommendations.index


def test_recommendations_are_sorted_descending():
    ratings = pd.DataFrame(
        {
            "Anchor A": [5, 4, 1],
            "Anchor B": [4, 5, 1],
            "High Pick": [np.nan, 5, 1],
            "Low Pick": [np.nan, 3, 5],
        },
        index=["Alice", "Ben", "Chloe"],
    )

    recommendations = recommend_books(ratings, "Alice", k=2, n=2)

    assert recommendations.tolist() == sorted(recommendations.tolist(), reverse=True)


def test_mae_returns_numeric_value():
    train_ratings = pd.DataFrame(
        {
            "Book A": [5, 4, 1],
            "Book B": [np.nan, 5, 2],
            "Book C": [3, 4, 5],
        },
        index=["Alice", "Ben", "Chloe"],
    )
    test_ratings = pd.DataFrame(
        {
            "Book A": [np.nan, np.nan, np.nan],
            "Book B": [4, np.nan, np.nan],
            "Book C": [np.nan, np.nan, np.nan],
        },
        index=["Alice", "Ben", "Chloe"],
    )

    mae = mean_absolute_error(train_ratings, test_ratings, k=2)

    assert isinstance(mae, float)
    assert not np.isnan(mae)


def item_based_ratings():
    return pd.DataFrame(
        {
            "Anchor": [5, 4, 1, 2],
            "Similar Pick": [np.nan, 4, 1, 2],
            "Opposite Pick": [np.nan, 1, 5, 4],
            "Known Pick": [3, 3, 4, 2],
        },
        index=["Alice", "Ben", "Chloe", "Dana"],
    )


def test_item_similarity_returns_positive_similarity_for_similar_books():
    ratings = item_based_ratings()

    similarity = item_similarity(ratings["Anchor"], ratings["Similar Pick"])

    assert similarity > 0


def test_item_similarity_with_less_than_two_overlapping_ratings_returns_zero():
    item_a = pd.Series({"Alice": 5, "Ben": np.nan, "Chloe": np.nan})
    item_b = pd.Series({"Alice": 4, "Ben": 3, "Chloe": np.nan})

    assert item_similarity(item_a, item_b) == 0.0


def test_top_k_similar_items_excludes_target_and_negative_similarities():
    ratings = item_based_ratings()

    similar_items = top_k_similar_items(ratings, "Anchor", k=3)

    assert "Anchor" not in similar_items.index
    assert "Similar Pick" in similar_items.index
    assert "Opposite Pick" not in similar_items.index
    assert (similar_items > 0).all()


def test_item_based_predictions_preserve_known_ratings():
    ratings = item_based_ratings()

    predictions = predict_ratings_item_based(ratings, "Alice", k=2)

    assert predictions["Anchor"] == 5.0
    assert predictions["Known Pick"] == 3.0


def test_item_based_predictions_use_similar_rated_books_for_unrated_book():
    ratings = item_based_ratings()

    predictions = predict_ratings_item_based(ratings, "Alice", k=1)

    assert predictions["Similar Pick"] == 5.0


def test_item_based_recommendations_only_include_unrated_books_and_respect_n():
    ratings = item_based_ratings()

    recommendations = recommend_books_item_based(ratings, "Alice", k=2, n=1)

    assert len(recommendations) == 1
    assert set(recommendations.index).issubset({"Similar Pick", "Opposite Pick"})


def test_item_based_mae_returns_finite_float():
    train_ratings = item_based_ratings()
    test_ratings = pd.DataFrame(
        {
            "Anchor": [np.nan, np.nan, np.nan, np.nan],
            "Similar Pick": [4, np.nan, np.nan, np.nan],
            "Opposite Pick": [np.nan, np.nan, np.nan, np.nan],
            "Known Pick": [np.nan, np.nan, np.nan, np.nan],
        },
        index=train_ratings.index,
    )

    mae = mean_absolute_error_item_based(train_ratings, test_ratings, k=2)

    assert isinstance(mae, float)
    assert np.isfinite(mae)
