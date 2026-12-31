from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.metrics.pairwise import linear_kernel


# Project root
BASE_DIR = Path(__file__).resolve().parent

# Deployment artifact paths
DATA_PATH = (
    BASE_DIR
    / "data"
    / "deployment"
    / "amazon_deployment_products.parquet"
)

MATRIX_PATH = (
    BASE_DIR
    / "models"
    / "tfidf_deployment_matrix.npz"
)

VECTORIZER_PATH = (
    BASE_DIR
    / "models"
    / "tfidf_deployment_vectorizer.pkl"
)


# Load deployment artifacts
df = pd.read_parquet(DATA_PATH)

tfidf = joblib.load(VECTORIZER_PATH)

tfidf_matrix = load_npz(MATRIX_PATH)


# Validate alignment
if len(df) != tfidf_matrix.shape[0]:
    raise ValueError(
        "Product dataset and TF-IDF matrix are not aligned."
    )

if not df["asin"].is_unique:
    raise ValueError("Duplicate ASINs found.")


def search_product(product_name, limit=10):

    matches = df[
        df["title"].str.contains(
            product_name,
            case=False,
            na=False,
            regex=False
        )
    ]

    return matches[
        [
            "asin",
            "title",
            "category_name",
            "price",
            "stars",
            "reviews"
        ]
    ].head(limit)


def recommend_products(
    product_asin,
    top_n=10,
    alpha=0.7
):

    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n <= 0:
        raise ValueError("top_n must be a positive integer.")

    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1.")

    matches = df.index[
        df["asin"] == product_asin
    ].tolist()

    if not matches:
        return pd.DataFrame()

    product_idx = matches[0]

    similarity_scores = linear_kernel(
        tfidf_matrix[product_idx],
        tfidf_matrix
    ).ravel()

    # Exclude the selected product
    similarity_scores[product_idx] = 0

    # Keep products with positive similarity
    candidate_indices = np.flatnonzero(
        similarity_scores > 0
    )

    if len(candidate_indices) == 0:
        return pd.DataFrame()

    candidates = df.iloc[candidate_indices].copy()

    candidates["similarity_score"] = (
        similarity_scores[candidate_indices]
    )

    candidates["popularity_score"] = (
        pd.to_numeric(
            candidates["popularity_score"],
            errors="coerce"
        ).fillna(0).clip(0, 1)
    )

    candidates["hybrid_score"] = (
        alpha * candidates["similarity_score"]
        + (1 - alpha) * candidates["popularity_score"]
    )

    candidates = candidates.sort_values(
        "hybrid_score",
        ascending=False
    )

    result_columns = [
        "asin",
        "title",
        "category_name",
        "price",
        "stars",
        "reviews",
        "popularity_score",
        "similarity_score",
        "hybrid_score",
        "productURL",
        "imgUrl"
    ]

    return candidates[result_columns].head(top_n)