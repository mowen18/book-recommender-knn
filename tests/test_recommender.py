import numpy as np
import pandas as pd

from src.recommender import (
    mean_absolute_error,
    pearson_similarity,
    recommend_books,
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
