"""User-based collaborative filtering helpers for book recommendations."""

from __future__ import annotations

import numpy as np
import pandas as pd


def pearson_similarity(user_a: pd.Series, user_b: pd.Series) -> float:
    """Return Pearson similarity for two users over their co-rated books."""
    paired = pd.concat([user_a, user_b], axis=1).dropna()

    if len(paired) < 2:
        return 0.0

    ratings_a = paired.iloc[:, 0].astype(float)
    ratings_b = paired.iloc[:, 1].astype(float)

    if np.isclose(ratings_a.var(ddof=0), 0.0) or np.isclose(ratings_b.var(ddof=0), 0.0):
        return 0.0

    similarity = ratings_a.corr(ratings_b)
    if pd.isna(similarity):
        return 0.0

    return float(similarity)


def top_k_neighbors(
    train_ratings: pd.DataFrame, target_user: str, k: int
) -> pd.Series:
    """Return the top k positively similar users for the target user."""
    if target_user not in train_ratings.index:
        raise KeyError(f"Unknown target user: {target_user}")

    similarities = {}
    target_ratings = train_ratings.loc[target_user]

    for user, ratings in train_ratings.iterrows():
        if user == target_user:
            continue

        similarity = pearson_similarity(target_ratings, ratings)
        if similarity > 0:
            similarities[user] = similarity

    neighbors = pd.Series(similarities, dtype=float).sort_values(ascending=False)
    return neighbors.head(k)


def predict_ratings(
    train_ratings: pd.DataFrame, target_user: str, k: int
) -> pd.Series:
    """Predict ratings for every book for a target user."""
    if target_user not in train_ratings.index:
        raise KeyError(f"Unknown target user: {target_user}")

    target_ratings = train_ratings.loc[target_user]
    column_means = train_ratings.mean(axis=0, skipna=True)
    neighbors = top_k_neighbors(train_ratings, target_user, k)
    predictions = pd.Series(index=train_ratings.columns, dtype=float)

    for book in train_ratings.columns:
        if pd.notna(target_ratings[book]):
            predictions[book] = float(target_ratings[book])
            continue

        if neighbors.empty:
            predictions[book] = float(column_means[book])
            continue

        neighbor_ratings = train_ratings.loc[neighbors.index, book].dropna()
        usable_neighbors = neighbors.loc[neighbor_ratings.index]

        if neighbor_ratings.empty or np.isclose(usable_neighbors.abs().sum(), 0.0):
            predictions[book] = float(column_means[book])
            continue

        weighted_sum = float((neighbor_ratings * usable_neighbors).sum())
        similarity_sum = float(usable_neighbors.abs().sum())
        predictions[book] = weighted_sum / similarity_sum

    return predictions


def recommend_books(
    train_ratings: pd.DataFrame, target_user: str, k: int = 3, n: int = 5
) -> pd.Series:
    """Recommend up to n unrated books for a target user."""
    if target_user not in train_ratings.index:
        raise KeyError(f"Unknown target user: {target_user}")

    predictions = predict_ratings(train_ratings, target_user, k)
    unrated_books = train_ratings.loc[target_user].isna()

    return predictions.loc[unrated_books].sort_values(ascending=False).head(n)


def mean_absolute_error(
    train_ratings: pd.DataFrame, test_ratings: pd.DataFrame, k: int
) -> float:
    """Return MAE over known ratings in the test matrix."""
    errors = []

    for user in test_ratings.index:
        if user not in train_ratings.index:
            continue

        predictions = predict_ratings(train_ratings, user, k)
        actual_ratings = test_ratings.loc[user].dropna()

        for book, actual in actual_ratings.items():
            if book not in predictions.index or pd.isna(predictions[book]):
                continue
            errors.append(abs(float(actual) - float(predictions[book])))

    if not errors:
        return float("nan")

    return float(np.mean(errors))
