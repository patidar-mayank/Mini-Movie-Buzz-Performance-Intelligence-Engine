"""
Generate architecture diagram PNG using matplotlib.
Run: python architecture/generate_diagram.py
Output: architecture/architecture_diagram.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

fig, ax = plt.subplots(1, 1, figsize=(22, 15))
ax.set_xlim(0, 22)
ax.set_ylim(0, 15)
ax.axis("off")
fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#0d1117")

C = {
    "source":    "#1a1a2e",
    "ingest":    "#16213e",
    "transform": "#0f3460",
    "feature":   "#533483",
    "storage":   "#1b4332",
    "ml":        "#2d6a4f",
    "llm":       "#6a0572",
    "dash":      "#023e8a",
    "aws":       "#b5451b",
    "gcp":       "#1a3a1a",
    "text":      "#ffffff",
    "sub":       "#cccccc",
    "arrow":     "#888888",
}


def box(ax, x, y, w, h, label, sublabel="", color="#16213e", fontsize=9):
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.06",
        facecolor=color, edgecolor="#ffffff",
        linewidth=0.8, zorder=3,
    )
    ax.add_patch(rect)
    ty = y + h / 2 + (0.13 if sublabel else 0)
    ax.text(x + w / 2, ty, label, ha="center", va="center",
            color=C["text"], fontsize=fontsize, fontweight="bold", zorder=4)
    if sublabel:
        ax.text(x + w / 2, y + h / 2 - 0.18, sublabel,
                ha="center", va="center",
                color=C["sub"], fontsize=7, zorder=4)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color=C["arrow"], lw=1.2),
        zorder=2,
    )


def section(ax, x, y, text, color="#48cae4"):
    ax.text(x, y, text, color=color, fontsize=8,
            fontstyle="italic", fontweight="bold", zorder=5)


# ── Title ─────────────────────────────────────────────────────────────────────
ax.text(11, 14.6, "Recobee Movie Intelligence  --  AWS Production Architecture",
        ha="center", va="center", color="white", fontsize=13, fontweight="bold")

# ── Row 1: Data Sources ───────────────────────────────────────────────────────
section(ax, 0.2, 13.8, "DATA SOURCES", "#e94560")
box(ax, 0.3, 13.0, 3.0, 0.7, "TMDB API", "/movie/popular + /movie/{id}", C["source"])
box(ax, 3.6, 13.0, 3.0, 0.7, "YouTube Data API v3", "viewCount + likeCount", C["source"])

# ── Row 2: Ingestion ──────────────────────────────────────────────────────────
section(ax, 0.2, 12.6, "A. INGESTION  (src/ingestion/)", "#48cae4")
box(ax, 0.3, 11.7, 2.4, 0.7, "tmdb_fetcher.py", "fetch_all_movies()", C["ingest"])
box(ax, 2.9, 11.7, 2.4, 0.7, "youtube_fetcher.py", "enrich_with_youtube()", C["ingest"])
box(ax, 5.5, 11.7, 2.4, 0.7, "validator.py", "validate_batch()", C["ingest"])
box(ax, 8.1, 11.7, 2.4, 0.7, "persistence.py", "save_raw() -> JSON", C["ingest"])

# ── Row 3: Transform + Features ───────────────────────────────────────────────
section(ax, 0.2, 11.3, "B. TRANSFORM  (src/transformation/)", "#c77dff")
box(ax, 0.3, 10.4, 3.8, 0.7, "cleaner.py", "flatten | cast | genre | YT stats", C["transform"])

section(ax, 4.4, 11.3, "C. FEATURE ENGINEERING  (src/features/)", "#c77dff")
box(ax, 4.4, 10.4, 2.1, 0.7, "buzz_score", "pop+votes+rating+YT", C["feature"])
box(ax, 6.7, 10.4, 2.1, 0.7, "engagement_rate", "likes / views", C["feature"])
box(ax, 9.0, 10.4, 2.1, 0.7, "star_power", "cast freq proxy", C["feature"])
box(ax, 11.3, 10.4, 2.1, 0.7, "release_month", "is_holiday_release", C["feature"])
box(ax, 13.6, 10.4, 2.1, 0.7, "budget_tier", "genre_count", C["feature"])

# ── Row 4: Storage ────────────────────────────────────────────────────────────
section(ax, 0.2, 10.0, "D. STORAGE", "#52b788")
box(ax, 0.3, 9.1, 2.6, 0.7, "data/raw/", "movies_raw.json", C["storage"])
box(ax, 3.2, 9.1, 2.6, 0.7, "data/processed/", "movies_processed.csv", C["storage"])
box(ax, 6.1, 9.1, 2.6, 0.7, "MongoDB", "movies_raw collection", C["storage"])
box(ax, 9.0, 9.1, 2.6, 0.7, "MongoDB", "movies_processed", C["storage"])

# ── Row 5: ML ─────────────────────────────────────────────────────────────────
section(ax, 0.2, 8.7, "E. CLASSICAL ML  (src/models/)", "#52b788")
box(ax, 0.3, 7.8, 2.1, 0.7, "DummyClassifier", "baseline", C["ml"])
box(ax, 2.6, 7.8, 2.1, 0.7, "LogisticRegression", "interpretable", C["ml"])
box(ax, 4.9, 7.8, 2.1, 0.7, "RandomForest", "ensemble", C["ml"])
box(ax, 7.2, 7.8, 2.1, 0.7, "XGBoost", "AUC = 0.91", C["ml"])
box(ax, 9.5, 7.8, 2.4, 0.7, "buzz_model.pkl", "model_metrics.json", C["ml"])

# ── Row 5b: LLM ───────────────────────────────────────────────────────────────
section(ax, 12.2, 8.7, "F. LLM  (src/llm/)", "#c77dff")
box(ax, 12.2, 7.8, 2.4, 0.7, "Groq / Bedrock", "llama-3.3-70b / Claude", C["llm"])
box(ax, 14.8, 7.8, 2.4, 0.7, "Mock Fallback", "deterministic template", C["llm"])
box(ax, 17.4, 7.8, 2.4, 0.7, "Quality Checks", "length + grounding", C["llm"])

# ── Row 6: Dashboard ──────────────────────────────────────────────────────────
section(ax, 0.2, 7.4, "G. STREAMLIT DASHBOARD  (dashboard/app.py)", "#48cae4")
box(ax, 0.3, 6.5, 3.0, 0.7, "Leaderboard", "Top-N buzz ranking", C["dash"])
box(ax, 3.5, 6.5, 3.0, 0.7, "EDA + Insights", "7 insights | 7 charts", C["dash"])
box(ax, 6.7, 6.5, 3.0, 0.7, "Genre Analysis", "holiday comparison", C["dash"])
box(ax, 9.9, 6.5, 3.0, 0.7, "Movie Detail", "radar + AI summary", C["dash"])
box(ax, 13.1, 6.5, 3.0, 0.7, "ML Model Tab", "feature importance", C["dash"])

# ── Row 7: AWS ────────────────────────────────────────────────────────────────
section(ax, 0.2, 6.1, "H. AWS PRODUCTION  (S3 + Lambda LIVE | Step Fn + SageMaker + Bedrock DESIGNED)", "#ffd60a")
box(ax, 0.3, 4.9, 3.0, 1.0, "Amazon S3  [LIVE]",
    "recobee-data-mayank-2025\nraw/ processed/ models/", C["aws"])
box(ax, 3.5, 4.9, 3.0, 1.0, "AWS Lambda  [LIVE]",
    "S3-triggered pipeline\n752ms | 195MB RAM", C["aws"])
box(ax, 6.7, 4.9, 3.0, 1.0, "Step Functions",
    "orchestrate 6 steps\n[designed]", C["aws"])
box(ax, 9.9, 4.9, 3.0, 1.0, "Amazon SageMaker",
    "train | score | registry\n[designed]", C["aws"])
box(ax, 13.1, 4.9, 3.0, 1.0, "Amazon Bedrock",
    "Claude 3 Haiku\nbuzz summaries [stub]", C["aws"])
box(ax, 16.3, 4.9, 3.0, 1.0, "CloudWatch  [LIVE]",
    "logs | alarms\nbudget alerts", C["aws"])

# ── Row 8: GCP ────────────────────────────────────────────────────────────────
section(ax, 0.2, 4.5, "GCP EQUIVALENTS", "#aaaaaa")
gcp = [
    ("Cloud Storage", "equiv S3"),
    ("Cloud Functions", "equiv Lambda"),
    ("Cloud Workflows", "equiv Step Fn"),
    ("Vertex AI", "equiv SageMaker"),
    ("Gemini API", "equiv Bedrock"),
    ("Cloud Monitoring", "equiv CloudWatch"),
]
for i, (name, equiv) in enumerate(gcp):
    box(ax, 0.3 + i * 3.3, 3.6, 3.0, 0.7, name, equiv, C["gcp"])

# ── Arrows ────────────────────────────────────────────────────────────────────
# sources -> ingestion
arrow(ax, 1.8, 13.0, 1.5, 12.4)
arrow(ax, 5.1, 13.0, 4.1, 12.4)
# ingestion chain
arrow(ax, 2.7, 12.05, 2.9, 12.05)
arrow(ax, 5.3, 12.05, 5.5, 12.05)
arrow(ax, 7.9, 12.05, 8.1, 12.05)
# ingestion -> transform
arrow(ax, 1.5, 11.7, 2.0, 11.1)
# transform -> features
arrow(ax, 4.1, 10.4, 5.5, 11.1)
# features -> storage
arrow(ax, 7.5, 10.4, 1.6, 9.8)
arrow(ax, 7.5, 10.4, 7.4, 9.8)
# storage -> ML
arrow(ax, 4.5, 9.1, 5.9, 8.5)
# ML -> dashboard
arrow(ax, 5.9, 7.8, 5.2, 7.2)
# LLM -> dashboard
arrow(ax, 13.4, 7.8, 11.4, 7.2)
# storage -> S3
arrow(ax, 4.5, 9.1, 1.8, 5.9)
# S3 -> Lambda
arrow(ax, 3.3, 5.4, 3.5, 5.4)
# Lambda -> Step Fn
arrow(ax, 6.5, 5.4, 6.7, 5.4)
# Step Fn -> SageMaker
arrow(ax, 9.7, 5.4, 9.9, 5.4)
# SageMaker -> Bedrock
arrow(ax, 12.9, 5.4, 13.1, 5.4)
# Bedrock -> CloudWatch
arrow(ax, 16.1, 5.4, 16.3, 5.4)

# ── Legend ────────────────────────────────────────────────────────────────────
legend_items = [
    (C["source"],    "Data Sources"),
    (C["ingest"],    "Ingestion"),
    (C["transform"], "Transformation"),
    (C["feature"],   "Feature Engineering"),
    (C["storage"],   "Storage"),
    (C["ml"],        "ML Models"),
    (C["llm"],       "LLM Component"),
    (C["dash"],      "Dashboard"),
    (C["aws"],       "AWS (LIVE=deployed)"),
    (C["gcp"],       "GCP Equivalents"),
]
handles = [mpatches.Patch(facecolor=c, edgecolor="white", label=l)
           for c, l in legend_items]
ax.legend(handles=handles, loc="lower right", fontsize=7,
          facecolor="#1a1a2e", edgecolor="white", labelcolor="white",
          ncol=5, bbox_to_anchor=(1.0, 0.0))

OUT = Path(__file__).resolve().parent
plt.tight_layout(pad=0.3)
plt.savefig(OUT / "architecture_diagram.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("Saved: " + str(OUT / "architecture_diagram.png"))
