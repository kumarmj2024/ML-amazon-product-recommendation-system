# Amazon Product Recommendation System
## Project Overview
An end-to-end Machine Learning project that recommends relevant Amazon products using Content-Based Filtering, Popularity-Based Ranking, and a Hybrid Recommendation System.
## Project Objectives
- Build a product recommendation engine.
- Recommend products based on product-title and category similarity.
- Rank products using ratings, reviews, and purchase activity.
- Combine content similarity and popularity into a hybrid score.
- Deploy an interactive recommendation application.
## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity
- SciPy
- Streamlit
- Git and GitHub
## Recommendation Approaches
### 1.Content-Based Filtering
Uses TF-IDF features and cosine similarity to identify products with similar descriptions.
### 2.Popularity-Based Recommendation
Uses product ratings, review counts, purchase activity, and bestseller information to calculate popularity scores.
### 3.Hybrid Recommendation
Combines content similarity and popularity.
Hybrid Score:
alpha * Similarity Score + (1 - alpha) * Popularity Score

## Dataset
The project uses Amazon product and category datasets.
The available dataset contains product-level information, including product titles, categories, prices, ratings, reviews, and purchase activity.
## Project Structure
- app/ – Streamlit application
- data/ – Dataset storage
- models/ – Saved ML artifacts
- notebooks/ – Model development and experimentation
- recommendation_engine.py – Recommendation functions
## Installation

git clone  https://github.com/kumarmj2024/ML-amazon-product-recommendation-system.git<br>
cd ML-amazon-product-recommendation-system<br>
pip install -r requirements.txt<br>
streamlit run app/streamlit_app.py
## Evaluation
The recommendation system is evaluated using metrics such as:
- Precision@K
- Recall@K
- Catalog Coverage
- Recommendation Diversity
- Intra-list Similarity

## Future Improvements
- Personalized recommendations using user interaction data.
- Advanced learning-to-rank models.
- Improved product metadata.
- Larger-scale model serving.
- Real-time product data integration.

## Live Demo
https://ml-amazon-appuct-recommendation-system-5ckddwnnjdgfwf8xj6kdde.streamlit.app/