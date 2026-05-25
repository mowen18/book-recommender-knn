# Book Recommender KNN

A polished mini portfolio project demonstrating a user-based collaborative filtering recommender for books with pandas and NumPy.

The project starts from a small user-item ratings matrix, finds similar readers with Pearson correlation, predicts unrated books from nearby users, and returns ranked book recommendations. The reusable recommendation logic lives in a tested Python module, with a clean notebook walkthrough for exploration and presentation.

## Project Overview

This project shows the core workflow behind a memory-based recommender system:

- Represent reader preferences as a user-item ratings matrix.
- Compare users by Pearson similarity over co-rated books.
- Select the top `k` most similar neighbors for a target user.
- Predict missing ratings from neighbor ratings weighted by similarity.
- Recommend books the target user has not already rated.
- Evaluate predictions by masking known ratings for existing users and measuring mean absolute error.

## Collaborative Filtering Approach

User-based collaborative filtering assumes that readers with similar rating patterns can help predict each other's preferences. For a target user, the recommender compares ratings against other users on overlapping books, keeps positively correlated neighbors, and uses those neighbors to estimate ratings for unread books.

When no usable neighbors exist for a prediction, the model falls back to the average rating for that book. This keeps recommendations reproducible and avoids failing on sparse examples.

## Evaluation

Evaluation is done by masking known ratings for existing users, predicting those hidden ratings from the remaining data, and calculating mean absolute error (MAE). Lower MAE means the predicted ratings are closer to the held-out known ratings.

This evaluation does not represent a full cold-start scenario for completely new users. It measures how well the collaborative filtering logic can recover hidden ratings for users already present in the ratings matrix.

## Project Structure

```text
.
├── data/
│   └── sample_book_ratings.csv
├── notebooks/
│   └── 01_book_recommender_demo.ipynb
├── src/
│   └── recommender.py
├── tests/
│   └── test_recommender.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Tests

```bash
source .venv/bin/activate
python -m pytest
```

## Run The Demo Notebook

```bash
source .venv/bin/activate
jupyter notebook notebooks/01_book_recommender_demo.ipynb
```

## Example Output

The demo notebook shows a target user's nearest neighbors, predicted ratings for unrated books, top-N recommendations, and an MAE comparison across `k` values.

Current masked-rating result:

```text
Best k in this masked split: k=1 with MAE=1.188
```

## Current Limitations

- The included dataset is intentionally small and meant for reproducible demonstration rather than production-quality recommendations.
- The project currently implements user-based collaborative filtering only, with no item-based model or matrix-factorization model.
- Cold-start users and cold-start items are not fully addressed.

## Future Improvements

- Add a larger public ratings dataset and a repeatable preprocessing pipeline.
- Compare user-based collaborative filtering with item-based collaborative filtering.
- Add matrix factorization or nearest-neighbor model variants.
- Improve evaluation with repeated train/test splits or cross-validation.
- Package the recommender as a small command-line tool or lightweight web demo.
