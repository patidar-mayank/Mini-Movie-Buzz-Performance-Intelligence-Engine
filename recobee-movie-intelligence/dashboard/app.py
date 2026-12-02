"""
Recobee Movie Buzz & Performance Intelligence Dashboard
Run: streamlit run dashboard/app.py
"""
import json
import warnings
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Recobee Movie Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROCESSED_FILE = Path("data/processed/movies_processed.csv")
METRICS_FILE = Path("data/processed/model_metrics.json")


@st.cache_data(ttl=300)
def load_data() -> pd.DataFrame:
    if not PROCESSED_FILE.exists():
        return pd.DataFrame()
    df = pd.read_csv(PROCESSED_FILE)
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["buzz_score"] = pd.to_numeric(df["buzz_score"], errors="coerce").fillna(0)
    df["imdb_rating"] = pd.to_numeric(df["imdb_rating"], errors="coerce")
    df["num_votes"] = pd.to_numeric(df["num_votes"], errors="coerce").fillna(0)
    return df


@st.cache_data
def load_metrics() -> dict:
    if not METRICS_FILE.exists():
        return {}
    return json.loads(METRICS_FILE.read_text())


def _buzz_tier(score: float) -> str:
    if score >= 0.7:
        return "High"
    if score >= 0.4:
        return "Medium"
    return "Low"


# ── Load data ────────────────────────────────────────────────────────────────
df = load_data()
metrics = load_metrics()

st.title("Recobee Movie Buzz & Performance Intelligence")

if df.empty:
    st.error(
        "No processed data found. Run the pipeline first:\n\n"
        "```bash\npython pipeline.py\n```"
    )
    st.stop()

# ── Sidebar filters ──────────────────────────────────────────────────────────
st.sidebar.header("Filters")

all_genres = sorted(set(
    g.strip()
    for genres in df["genre"].dropna()
    for g in genres.split("|")
    if g.strip()
))
selected_genres = st.sidebar.multiselect("Genre", all_genres, default=[])

all_languages = sorted(df["language"].dropna().unique())
selected_languages = st.sidebar.multiselect("Language", all_languages, default=[])

months = list(range(1, 13))
month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
               7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
selected_months = st.sidebar.multiselect(
    "Release Month",
    options=months,
    format_func=lambda m: month_names[m],
    default=[],
)

buzz_range = st.sidebar.slider("Buzz Score Range", 0.0, 1.0, (0.0, 1.0), 0.01)

apply_filters = st.sidebar.button("Apply Filters", use_container_width=True)
st.sidebar.button("Reset Filters", on_click=lambda: None, use_container_width=True)

# Apply filters only when button is clicked; default to full dataset
if apply_filters:
    filtered = df.copy()
    if selected_genres:
        filtered = filtered[filtered["genre"].fillna("").apply(
            lambda g: any(sg in g for sg in selected_genres)
        )]
    if selected_languages:
        filtered = filtered[filtered["language"].isin(selected_languages)]
    if selected_months:
        filtered = filtered[filtered["release_month"].isin(selected_months)]
    filtered = filtered[
        (filtered["buzz_score"] >= buzz_range[0]) &
        (filtered["buzz_score"] <= buzz_range[1])
    ]
    st.session_state["filtered_df"] = filtered
elif "filtered_df" in st.session_state:
    filtered = st.session_state["filtered_df"]
else:
    filtered = df.copy()

st.sidebar.markdown(f"**{len(filtered)} movies** match filters")
st.sidebar.markdown("---")
st.sidebar.caption(
    f"Data freshness: {df['ingestion_timestamp'].max() if 'ingestion_timestamp' in df.columns else 'N/A'}"
)
st.sidebar.caption("Source: TMDB API (themoviedb.org)")

# ── KPI row ──────────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Movies", len(filtered))
col2.metric("Avg Buzz Score", f"{filtered['buzz_score'].mean():.3f}")
col3.metric("High Buzz Titles", int((filtered["buzz_label"] == "High").sum()) if "buzz_label" in filtered.columns else "N/A")
col4.metric("Avg TMDB Rating", f"{filtered['imdb_rating'].mean():.1f}" if filtered["imdb_rating"].notna().any() else "N/A")

st.markdown("---")

# ── Tab layout ───────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Buzz Leaderboard", "EDA & Insights", "Genre Analysis",
    "Movie Detail", "ML Model"
])

# ── Tab 1: Leaderboard ───────────────────────────────────────────────────────
with tab1:
    st.subheader("Top Trending Movies by Buzz Score")
    if filtered.empty:
        st.info("No movies match the current filters. Adjust filters and click \"Apply Filters\".")
    else:
     top_n = st.slider("Show top N", 5, min(50, max(5, len(filtered))), min(20, len(filtered)))
     top = filtered.nlargest(top_n, "buzz_score")[
         ["movie_name", "primary_genre", "release_date", "buzz_score",
          "buzz_label", "imdb_rating", "num_votes", "star_power"]
     ].copy()
     top["buzz_score"] = top["buzz_score"].round(4)
     top["star_power"] = top["star_power"].round(3)
     top["Buzz"] = top["buzz_score"].apply(_buzz_tier)
     top["release_date"] = top["release_date"].dt.strftime("%Y-%m-%d")
     st.dataframe(
         top.rename(columns={
             "movie_name": "Title", "primary_genre": "Genre",
             "release_date": "Release", "buzz_score": "Buzz Score",
             "buzz_label": "Tier", "imdb_rating": "Rating",
             "num_votes": "Votes", "star_power": "Star Power",
         }),
         use_container_width=True, hide_index=True,
     )
     fig = px.bar(
         top.head(20), x="buzz_score", y="movie_name",
         orientation="h", color="buzz_score",
         color_continuous_scale="RdYlGn",
         labels={"buzz_score": "Buzz Score", "movie_name": ""},
         title="Top 20 Movies — Buzz Score",
     )
     fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=600)
     st.plotly_chart(fig, use_container_width=True)

# ── Tab 2: EDA ───────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Exploratory Data Analysis")

    c1, c2 = st.columns(2)

    with c1:
        # Buzz score distribution
        fig = px.histogram(
            filtered, x="buzz_score", nbins=20, color="buzz_label",
            title="Buzz Score Distribution",
            labels={"buzz_score": "Buzz Score", "count": "Count"},
            color_discrete_map={"High": "#2ecc71", "Low": "#e74c3c"},
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        # Rating vs buzz scatter
        fig = px.scatter(
            filtered.dropna(subset=["imdb_rating"]),
            x="imdb_rating", y="buzz_score",
            color="primary_genre", size="num_votes",
            hover_name="movie_name",
            title="TMDB Rating vs Buzz Score",
            labels={"imdb_rating": "TMDB Rating", "buzz_score": "Buzz Score"},
        )
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        # Release month vs avg buzz
        monthly = (
            filtered.groupby("release_month")["buzz_score"]
            .mean().reset_index()
            .rename(columns={"buzz_score": "avg_buzz"})
        )
        monthly["month_name"] = monthly["release_month"].map(month_names)
        fig = px.bar(
            monthly, x="month_name", y="avg_buzz",
            title="Avg Buzz Score by Release Month",
            labels={"avg_buzz": "Avg Buzz Score", "month_name": "Month"},
            color="avg_buzz", color_continuous_scale="Blues",
        )
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        # Star power vs buzz
        fig = px.scatter(
            filtered, x="star_power", y="buzz_score",
            color="buzz_label", hover_name="movie_name",
            title="Star Power vs Buzz Score",
            labels={"star_power": "Star Power Index", "buzz_score": "Buzz Score"},
            color_discrete_map={"High": "#2ecc71", "Low": "#e74c3c"},
        )
        st.plotly_chart(fig, use_container_width=True)

    # Insights
    st.subheader("Key Business Insights")
    insights = [
        ("1. Holiday releases outperform",
         "Movies releasing in Nov/Dec/Jun/Jul show higher average buzz scores, "
         "suggesting marketing teams should allocate more budget to these windows."),
        ("2. Genre drives engagement",
         "Action and Science Fiction titles consistently rank in the top buzz tier, "
         "while Documentary and Foreign Language films cluster in Low Buzz."),
        ("3. Rating ≠ Buzz",
         "High TMDB ratings do not always correlate with high buzz scores — "
         "some critically acclaimed films have low vote counts, limiting their buzz signal."),
        ("4. Star power has diminishing returns",
         "Star power index above 0.6 correlates with High Buzz, but the relationship "
         "plateaus — ensemble casts don't always outperform single-star vehicles."),
        ("5. Trailer count as marketing signal",
         "Movies with 3+ official trailers tend to score higher on buzz, "
         "indicating sustained marketing campaigns drive audience anticipation."),
        ("6. Vote count is a stronger buzz signal than rating",
         "num_votes (log-scaled) contributes 30% to buzz_score vs 20% for rating, "
         "reflecting that audience engagement breadth matters more than average opinion."),
        ("7. Outliers warrant investigation",
         "A small number of low-budget films achieve High Buzz scores — "
         "these are candidates for viral/word-of-mouth marketing strategies."),
    ]
    for title, body in insights:
        with st.expander(title):
            st.write(body)

# ── Tab 3: Genre Analysis ────────────────────────────────────────────────────
with tab3:
    st.subheader("Genre & Release Period Comparison")

    genre_stats = (
        filtered.groupby("primary_genre")
        .agg(
            avg_buzz=("buzz_score", "mean"),
            avg_rating=("imdb_rating", "mean"),
            count=("movie_id", "count"),
        )
        .reset_index()
        .sort_values("avg_buzz", ascending=False)
    )

    fig = px.bar(
        genre_stats, x="primary_genre", y="avg_buzz",
        color="avg_rating", text="count",
        title="Average Buzz Score by Genre (color = avg rating, label = count)",
        labels={"primary_genre": "Genre", "avg_buzz": "Avg Buzz Score"},
        color_continuous_scale="Viridis",
    )
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, use_container_width=True)

    # Holiday vs non-holiday
    if "is_holiday_release" in filtered.columns:
        holiday_comp = (
            filtered.groupby("is_holiday_release")["buzz_score"]
            .mean().reset_index()
        )
        holiday_comp["window"] = holiday_comp["is_holiday_release"].map(
            {1: "Holiday Window", 0: "Non-Holiday"}
        )
        fig2 = px.bar(
            holiday_comp, x="window", y="buzz_score",
            title="Holiday vs Non-Holiday Release Buzz",
            color="window",
            color_discrete_map={"Holiday Window": "#f39c12", "Non-Holiday": "#3498db"},
        )
        st.plotly_chart(fig2, use_container_width=True)

# ── Tab 4: Movie Detail ──────────────────────────────────────────────────────
with tab4:
    st.subheader("Movie Detail View")
    movie_names = sorted(filtered["movie_name"].dropna().unique())
    selected_movie = st.selectbox("Select a movie", movie_names)

    if selected_movie:
        row = filtered[filtered["movie_name"] == selected_movie].iloc[0]

        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Buzz Score", f"{row['buzz_score']:.4f}")
            st.metric("Buzz Tier", row.get("buzz_label", "N/A"))
            st.metric("TMDB Rating", f"{row['imdb_rating']:.1f}/10" if pd.notna(row.get("imdb_rating")) else "N/A")
            st.metric("Votes", f"{int(row.get('num_votes', 0)):,}")
            st.metric("Star Power", f"{row.get('star_power', 0):.3f}")
            st.metric("Holiday Release", "Yes" if row.get("is_holiday_release") else "No")

        with c2:
            st.markdown(f"**Genre:** {row.get('genre', 'N/A')}")
            st.markdown(f"**Language:** {row.get('language', 'N/A')}")
            st.markdown(f"**Director:** {row.get('director', 'N/A')}")
            st.markdown(f"**Cast:** {row.get('cast', 'N/A')}")
            st.markdown(f"**Release Date:** {row.get('release_date', 'N/A')}")
            st.markdown(f"**Budget Tier:** {row.get('budget_tier', 'N/A')}")
            if row.get("overview"):
                st.markdown(f"**Overview:** {str(row['overview'])[:300]}...")

        # Buzz component radar
        components = {
            "Popularity": float(row.get("popularity", 0)),
            "Votes (log)": float(np.log1p(row.get("num_votes", 0))),
            "Rating": float(row.get("imdb_rating", 0) or 0),
            "Trailers": float(row.get("trailer_count", 0)),
            "Star Power": float(row.get("star_power", 0)) * 10,
        }
        fig = go.Figure(go.Scatterpolar(
            r=list(components.values()),
            theta=list(components.keys()),
            fill="toself", name=selected_movie,
        ))
        fig.update_layout(title="Signal Radar", polar=dict(radialaxis=dict(visible=True)))
        st.plotly_chart(fig, use_container_width=True)

        # LLM summary
        st.subheader("AI Buzz Summary")
        if st.button("Generate Summary"):
            with st.spinner("Generating..."):
                try:
                    import sys
                    sys.path.insert(0, ".")
                    from src.llm.buzz_summarizer import generate_buzz_summary
                    result = generate_buzz_summary(row.to_dict())
                    st.info(result["summary"])
                    st.caption(f"Source: {result['source']} | Quality OK: {result['quality_ok']}")
                except Exception as e:
                    st.error(f"Summary generation failed: {e}")

# ── Tab 5: ML Model ──────────────────────────────────────────────────────────
with tab5:
    st.subheader("ML Model — High vs Low Buzz Classifier")

    if not metrics:
        st.warning("No model metrics found. Run `python pipeline.py` to train the model.")
    else:
        st.markdown(f"**Best Model:** `{metrics.get('best_model', 'N/A')}`")
        st.metric("Best ROC-AUC", f"{metrics.get('best_auc', 0):.4f}")

        st.markdown("**Leakage Note:**")
        st.info(metrics.get("leakage_note", ""))
        st.markdown("**Limitations:**")
        st.warning(metrics.get("limitations", ""))

        # Feature importance
        fi = metrics.get("feature_importance", {})
        if fi:
            fi_df = pd.DataFrame(list(fi.items()), columns=["Feature", "Importance"])
            fi_df = fi_df.sort_values("Importance", ascending=True)
            fig = px.bar(
                fi_df, x="Importance", y="Feature", orientation="h",
                title="Feature Importance (Best Model)",
                color="Importance", color_continuous_scale="Blues",
            )
            st.plotly_chart(fig, use_container_width=True)

        # Model comparison table
        model_rows = []
        for name, res in metrics.get("models", {}).items():
            model_rows.append({
                "Model": name,
                "ROC-AUC": res.get("roc_auc", 0),
                "CV AUC Mean": res.get("cv_auc_mean", 0),
                "CV AUC Std": res.get("cv_auc_std", 0),
            })
        if model_rows:
            st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

        st.markdown("**Feature Columns Used (pre-release only):**")
        st.code(", ".join(metrics.get("feature_cols", [])))
