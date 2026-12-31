import sys
from pathlib import Path

import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. Import recommendation engine
# --------------------------------------------------

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)

from recommendation_engine import (
    df,
    search_product,
    recommend_products
)


# --------------------------------------------------
# 2. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Amazon Product Recommender",
    page_icon="🛍️",
    layout="wide"
)
st.markdown(
    """
    <style>

    .main {
        background-color: #f8fafc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1 {
        color: #1e293b;
        font-weight: 700;
    }

    h2, h3 {
        color: #334155;
    }

    div[data-testid="stButton"] button {
        border-radius: 10px;
        font-weight: 600;
    }

    div[data-testid="stFormSubmitButton"] button {
        border-radius: 10px;
        font-weight: 600;
    }

    </style>
    """,
    unsafe_allow_html=True
)

with st.sidebar:

    st.title("About the Project")

    st.write(
        """
        Amazon Product Recommendation System

        This application uses machine learning
        techniques to recommend products.
        """
    )

    st.divider()

    st.subheader("Recommendation Methods")

    st.write("1. TF-IDF")
    st.write("2. Cosine Similarity")
    st.write("3. Popularity Ranking")
    st.write("4. Hybrid Recommendation")

    st.divider()

    st.caption(
        "Built using Python, Scikit-learn and Streamlit."
    )


# --------------------------------------------------
# 3. Helper functions
# --------------------------------------------------

def format_price(value):

    if pd.isna(value):
        return "Price unavailable"

    return f"{value:,.2f}"


def render_product_cards(products):

    if products.empty:
        st.info("No products found.")
        return

    columns = st.columns(3)

    for i, (_, product) in enumerate(products.iterrows()):

        with columns[i % 3]:

            with st.container(border=True):

                # Product image
                image_url = product.get("imgUrl", "")

                if (
                    isinstance(image_url, str)
                    and image_url.startswith(("http://", "https://"))
                ):
                    st.image(
                        image_url,
                        use_container_width=True
                    )

                # Product title
                st.markdown(
                    f"**{product['title']}**"
                )

                # Category
                st.caption(
                    str(product.get("category_name", ""))
                )

                # Price
                price = product.get("price")

                if pd.notna(price):
                    st.write(
                        f"Price: {format_price(price)}"
                    )

                # Rating
                rating = product.get("stars")

                if pd.notna(rating) and rating > 0:
                    st.write(f"⭐ {rating:.1f} / 5")

                # Reviews
                reviews = product.get("reviews")

                if pd.notna(reviews):
                    st.caption(
                        f"{int(reviews):,} reviews"
                    )

                # Recommendation scores
                if pd.notna(
                    product.get("similarity_score", float("nan"))
                ):
                    st.caption(
                        f"Similarity: "
                        f"{product['similarity_score']:.3f}"
                    )

                if pd.notna(
                    product.get("hybrid_score", float("nan"))
                ):
                    st.caption(
                        f"Hybrid score: "
                        f"{product['hybrid_score']:.3f}"
                    )

                # Product URL
                product_url = product.get("productURL", "")

                if (
                    isinstance(product_url, str)
                    and product_url.startswith(("http://", "https://"))
                ):
                    st.link_button(
                        "View Product",
                        product_url,
                        use_container_width=True
                    )


# --------------------------------------------------
# 4. Application heading
# --------------------------------------------------

st.title("🛍️ Amazon Product Recommendation System")

st.write(
    "Discover similar products and explore popular "
    "products using machine learning."
)

st.divider()


# --------------------------------------------------
# 5. Navigation tabs
# --------------------------------------------------

search_tab, popular_tab, category_tab = st.tabs(
    [
        "🔍 Product Search",
        "🔥 Popular Products",
        "📂 Browse Categories"
    ]
)


# --------------------------------------------------
# 6. Product Search
# --------------------------------------------------

with search_tab:

    st.subheader("Find Similar Products")

    with st.form("product_search_form"):

        query = st.text_input(
            "Enter product name",
            placeholder="Example: Wireless Headphones"
        )

        search_clicked = st.form_submit_button(
            "Search Products"
        )

    if search_clicked:

        # Clear previous recommendations
        st.session_state.pop("recommendations", None)
        st.session_state.pop("selected_asin", None)

        if query.strip():

            matches = search_product(
                query.strip(),
                limit=20
            )

            st.session_state["search_results"] = matches

        else:

            st.session_state["search_results"] = pd.DataFrame()

    matches = st.session_state.get(
        "search_results",
        pd.DataFrame()
    )

    if not matches.empty:

        st.subheader("Select a product")

        asin_options = matches["asin"].tolist()

        title_lookup = dict(
            zip(matches["asin"], matches["title"])
        )

        selected_asin = st.selectbox(
            "Choose the exact product",
            options=asin_options,
            format_func=lambda asin: title_lookup[asin],
            key="selected_asin"
        )

        alpha = st.slider(
            "Content similarity weight",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.05,
            help="The remaining weight is assigned to popularity."
        )

        if st.button("Get Recommendations"):

            with st.spinner("Finding similar products..."):

                recommendations = recommend_products(
                    selected_asin,
                    top_n=10,
                    alpha=alpha
                )

                st.session_state["recommendations"] = (
                    recommendations
                )

        recommendations = st.session_state.get(
            "recommendations",
            pd.DataFrame()
        )

        if isinstance(recommendations, pd.DataFrame):

            if not recommendations.empty:

                st.divider()

                st.subheader("Recommended Products")

                render_product_cards(recommendations)

            elif "recommendations" in st.session_state:

                st.warning(
                    "No similar products were found."
                )

    elif search_clicked:

        st.warning("No matching products found.")


# --------------------------------------------------
# 7. Popular Products
# --------------------------------------------------

@st.cache_data
def get_popular_products(top_n):

    return (
        df.sort_values(
            by="popularity_score",
            ascending=False
        )
        .head(top_n)
        .copy()
    )
with popular_tab:

    st.subheader("Popular Products")

    top_n = st.selectbox(
        "Number of products",
        [6, 9, 12, 15, 20],
        index=2,
        key="popular_top_n"
    )

    popular_products = get_popular_products(top_n)

    render_product_cards(popular_products)


# --------------------------------------------------
# 8. Browse Categories
# --------------------------------------------------

with category_tab:

    st.subheader("Explore Product Categories")

    categories = sorted(
        df["category_name"]
        .dropna()
        .unique()
        .tolist()
    )

    selected_category = st.selectbox(
        "Choose a category",
        categories
    )

    category_products = df[
        df["category_name"] == selected_category
    ]

    category_products = category_products.sort_values(
        by="popularity_score",
        ascending=False
    ).head(12)

    st.write(
        f"Popular products in {selected_category}"
    )

    render_product_cards(category_products)





# --------------------------------------------------
# 9. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Built using Python, Pandas, Scikit-learn and Streamlit. "
    "Recommendations are generated using content similarity "
    "and product popularity."
)