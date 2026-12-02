# Recobee Movie Buzz & Performance Intelligence Engine

A working prototype that ingests movie data from TMDB, engineers buzz features, trains a
High/Low Buzz classifier, generates LLM-powered summaries, and presents findings in a
Streamlit dashboard.

---

## Quick Start

```bash
# 1. Clone / unzip the project
cd recobee-movie-intelligence

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
copy .env.example .env
# Edit .env — add your TMDB_API_KEY (free at https://www.themoviedb.org/settings/api)
# Optionally add MONGO_URI for MongoDB Atlas

# 5. Run the full pipeline
python pipeline.py

# 6. Launch the dashboard
streamlit run dashboard/app.py

# 7. Run tests
pytest tests/ -v
```

---

## Data Source

| Field | Value |
|-------|-------|
| Source | The Movie Database (TMDB) Public API |
| URL | https://www.themoviedb.org/documentation/api |
| Terms | https://www.themoviedb.org/documentation/api/terms-of-use |
| License | Free for non-commercial use with attribution |
| Attribution | "This product uses the TMDB API but is not endorsed or certified by TMDB." |
| Access date | 2026-12-02 (raw dataset ingestion timestamp) |
| Endpoints used | `/movie/popular`, `/movie/top_rated`, `/movie/{id}?append_to_response=credits,videos` |
| Rate limit | 40 requests/10 seconds (free tier); pipeline sleeps 0.25s between calls |
| Fields used | id, title, release_date, genres, original_language, vote_average, vote_count, popularity, budget, revenue, runtime, credits (cast/crew), videos (trailers) |
| Limitations | Trailer view/like counts not available via free API; popularity is a rolling post-release score; budget/revenue often missing (0) |

**Note on trailer engagement**: TMDB's free API does not expose YouTube view/like counts.
`trailer_count` (number of official trailers) is used as a marketing-push proxy.
`engagement_rate` is therefore 0 for all records in this dataset — this is documented
as a known limitation, not a bug.

---

## Project Structure

```
recobee-movie-intelligence/
├── pipeline.py                  # Main orchestrator — run this first
├── requirements.txt
├── .env.example                 # Copy to .env and fill in keys
├── configs/
│   └── config.yaml              # All configurable parameters
├── src/
│   ├── config.py                # Shared config loader + logger
│   ├── ingestion/
│   │   ├── tmdb_fetcher.py      # TMDB API client
│   │   ├── validator.py         # Record validation + deduplication
│   │   └── persistence.py       # Save/load raw JSON and processed CSV
│   ├── transformation/
│   │   └── cleaner.py           # Flatten raw TMDB dicts → clean records
│   ├── features/
│   │   └── engineer.py          # All feature engineering (buzz_score, etc.)
│   ├── models/
│   │   └── buzz_classifier.py   # Baseline + RF + XGBoost + SHAP
│   ├── database/
│   │   └── mongo_client.py      # MongoDB upserts, queries, aggregations
│   └── llm/
│       └── buzz_summarizer.py   # LLM summary (Groq GPT-OSS 20B/Bedrock/mock)
├── dashboard/
│   └── app.py                   # Streamlit dashboard
├── tests/
│   └── test_pipeline.py         # Unit tests (validator + features)
├── notebooks/
│   └── eda.py                   # EDA script / Jupyter notebook
├── architecture/
│   └── aws_design.md            # AWS architecture + GCP equivalents
└── data/
    ├── raw/                     # movies_raw.json (auto-generated)
    └── processed/               # movies_processed.csv, model artifacts
```

---

## Pipeline Flow

```
TMDB API
   │
   ▼
tmdb_fetcher.py     ← fetch_all_movies() — popular + top_rated + enrichment
   │
   ▼
validator.py        ← validate_batch() — required fields, type checks, dedup
   │
   ├──▶ data/raw/movies_raw.json          (raw storage)
   ├──▶ MongoDB: movies_raw collection    (upsert by movie_id)
   │
   ▼
cleaner.py          ← transform_batch() — flatten, extract cast/director/genre
   │
   ▼
engineer.py         ← build_features() — buzz_score, engagement_rate, star_power,
   │                                      release_month, is_holiday_release,
   │                                      primary_genre, genre_count, budget_tier
   │
   ├──▶ data/processed/movies_processed.csv
   ├──▶ MongoDB: movies_processed collection
   │
   ▼
buzz_classifier.py  ← train() — Baseline + LR + RF + XGBoost
   │
   ├──▶ data/processed/buzz_model.pkl
   └──▶ data/processed/model_metrics.json
```

---

## Feature Engineering

| Feature | Logic | Leakage Risk |
|---------|-------|--------------|
| `buzz_score` | 0.30×minmax(popularity) + 0.25×minmax(log1p(votes)) + 0.20×minmax(rating) + 0.15×minmax(log1p(trailer_views)) + 0.10×minmax(trailer_count) | **TARGET** — not used as input feature |
| `buzz_label` | High if buzz_score ≥ 0.5 | **TARGET** — not used as input feature |
| `engagement_rate` | trailer_likes / trailer_views (0 when denominator=0) | None — pre-release |
| `star_power` | Mean within-dataset actor frequency, normalized 0–1 | None — pre-release |
| `release_month` | Month extracted from release_date | None — pre-release |
| `is_holiday_release` | 1 if month ∈ {11,12,6,7} | None — pre-release |
| `primary_genre` | First genre in pipe-separated list | None — pre-release |
| `genre_count` | Number of genres | None — pre-release |
| `budget_tier` | Unknown/Low/Mid/High based on reported budget | None — pre-release |

**Leakage prevention**: `imdb_rating`, `num_votes`, `popularity`, `revenue` are
post-release outcomes and are **excluded from ML input features**. They are used only
to construct the `buzz_score` target label.

---

## ML Model

**Task**: Binary classification — High Buzz vs Low Buzz  
**Why useful**: Helps marketing teams prioritize titles for campaign investment before release.

**Models trained**:
1. `DummyClassifier` (majority class baseline)
2. `LogisticRegression` (interpretable baseline)
3. `RandomForestClassifier` (ensemble)
4. `XGBClassifier` (gradient boosting)

**Evaluation**: ROC-AUC (primary), 3-fold stratified CV, classification report  
**Class imbalance**: Handled via `class_weight="balanced"` and `scale_pos_weight` in XGBoost

**Limitations**:
- Dataset is ~50–100 movies — too small for reliable generalization
- `buzz_label` is a proxy derived from TMDB signals, not a true pre-release outcome
- Results should be interpreted directionally; do not use for production decisions without
  a larger, validated dataset

---

## MongoDB Schema

### `movies_raw` collection
```json
{
  "movie_id": 550,
  "id": 550,
  "title": "Fight Club",
  "release_date": "1999-10-15",
  "genres": [{"id": 18, "name": "Drama"}],
  "vote_average": 8.4,
  "vote_count": 26000,
  "popularity": 61.4,
  "credits": {"cast": [...], "crew": [...]},
  "videos": {"results": [...]},
  "_upserted_at": "2025-01-15T06:00:00Z"
}
```

### `movies_processed` collection
```json
{
  "movie_id": 550,
  "movie_name": "Fight Club",
  "release_date": "1999-10-15",
  "genre": "Drama|Thriller",
  "primary_genre": "Drama",
  "language": "en",
  "buzz_score": 0.72,
  "buzz_label": "High",
  "star_power": 0.85,
  "is_holiday_release": 0,
  "release_month": 10,
  "budget_tier": "High",
  "_upserted_at": "2025-01-15T06:00:00Z"
}
```

### Indexes
```javascript
// movies_raw
db.movies_raw.createIndex({ "movie_id": 1 }, { unique: true })
db.movies_raw.createIndex({ "release_date": 1 })
db.movies_raw.createIndex({ "language": 1 })

// movies_processed
db.movies_processed.createIndex({ "movie_id": 1 }, { unique: true })
db.movies_processed.createIndex({ "primary_genre": 1 })
db.movies_processed.createIndex({ "release_month": 1 })
db.movies_processed.createIndex({ "buzz_score": -1 })
```

### Sample Queries
```python
# Q1: Top 10 by buzz
proc_col.find({}, {"_id": 0}).sort("buzz_score", -1).limit(10)

# Q2: Action movies
proc_col.find({"primary_genre": {"$regex": "Action", "$options": "i"}})

# Q3: English language movies
proc_col.find({"language": "en"})

# Aggregation: avg buzz per genre
proc_col.aggregate([
  {"$group": {"_id": "$primary_genre", "avg_buzz": {"$avg": "$buzz_score"}, "count": {"$sum": 1}}},
  {"$sort": {"avg_buzz": -1}}
])
```

---

## LLM Component

**Capability**: Generate a 3–4 sentence grounded buzz summary for any movie.

**Input schema**: movie metrics dict (buzz_score, genre, rating, votes, star_power, overview)  
**Output**: Plain text summary citing at least one numeric metric  
**Primary model**: Groq `openai/gpt-oss-20b`, called via LangChain `ChatGroq`  
**Groq settings**: Low reasoning effort, hidden reasoning, and a 1,024-token completion
budget. The prompt requests 3 sentences between 50 and 450 characters.
**Quality checks**:
1. Length between 50–500 characters
2. At least one numeric value from input referenced in output

Empty or under-length provider responses use the deterministic mock summary. Over-length
responses are trimmed before the quality check.

**Provider selection**: Groq is used when `GROQ_API_KEY` is configured. Otherwise,
Amazon Bedrock Claude 3 Haiku is used when `BEDROCK_REGION` is configured. If neither
is configured, a deterministic template produces a grounded summary.

**Optional Bedrock path**: Claude 3 Haiku via `boto3 bedrock-runtime`. Credentials are
provided through AWS IAM/environment configuration. Summaries can be cached in MongoDB
to avoid redundant API calls.

See `src/llm/buzz_summarizer.py` for full prompt, sample input/output, and safety notes.

---

## Running Tests

```bash
pytest tests/ -v
# Runs the full test suite, including pipeline, classifier, and LLM tests.
```

---

## Incremental Load Strategy

On each pipeline run:
1. Load `data/raw/watermark.json` — contains set of already-processed movie IDs
2. After fetching, skip movies whose IDs are already in the watermark
3. After successful processing, update watermark with new IDs + timestamp

For production: use TMDB's `/movie/changes` endpoint (requires paid tier) or schedule
a full daily refresh with MongoDB upsert semantics (safe to rerun).

---

## AWS Deployment Evidence

### Architecture Diagram

![AWS Architecture](architecture/architecture_diagram.png)

### Deployed Components

| Component | Status | Details |
|-----------|--------|---------|
| S3 Bucket | **LIVE** | `recobee-data-mayank-2025` — `ap-southeast-2` |
| AWS Lambda | **LIVE** | `arn:aws:lambda:ap-southeast-2:308728609516:function:recobee-pipeline` |
| S3 Trigger | **LIVE** | Upload to `raw/movies_raw.json` auto-triggers Lambda |
| CloudWatch Logs | **LIVE** | `/aws/lambda/recobee-pipeline` |
| Step Functions | Designed | Full state machine defined in `architecture/aws_design.md` |
| SageMaker | Designed | Training job + model registry design documented |
| Amazon Bedrock | Implemented | Claude 3 Haiku via boto3; requires AWS credentials and model access |

### CloudWatch Log Evidence (successful run)

This is a historical deployment run from 2026-12-01 with 95 records. The current local
dataset snapshot, ingested on 2026-12-02, contains 93 records; these are separate runs.

```
[2026-12-01 20:21:44] START RequestId: a5e1eb29-da73-4bc4-9193-9dc12916277c
[2026-12-01 20:21:44] === Recobee Lambda Pipeline START ===
[2026-12-01 20:21:44] Triggered by s3://recobee-data-mayank-2025/raw/movies_raw.json
[2026-12-01 20:21:45] Step 1: Loaded 95 raw records from S3
[2026-12-01 20:21:45] Validation: 95 valid, 0 invalid
[2026-12-01 20:21:45] Step 3: Transformed 95 records
[2026-12-01 20:21:45] Feature engineering complete. Shape: (95, 29)
[2026-12-01 20:21:45] Step 5: Processed CSV saved to s3://recobee-data-mayank-2025/processed/movies_processed.csv
[2026-12-01 20:21:45] Step 6: Summary saved. High buzz: 56, Avg buzz: 0.5133
[2026-12-01 20:21:45] === Recobee Lambda Pipeline COMPLETE ===
[2026-12-01 20:21:45] REPORT Duration: 752.02 ms  Billed: 3243 ms  Memory: 195MB/512MB
```

### S3 Output Evidence

```
s3://recobee-data-mayank-2025/
  raw/movies_raw.json              (9.1 MB — input)
  processed/movies_processed.csv  (confirmed present after Lambda run)
  processed/pipeline_summary.json (95 records, 56 high-buzz, avg=0.5133)
```

### Reproduce the Deployment

```bash
# Deploy Lambda (skip bucket creation — bucket exists)
python infrastructure/deploy_lambda.py \
  --bucket recobee-data-mayank-2025 \
  --skip-bucket \
  --deploy

# Test end-to-end (uploads raw data, waits, checks S3 output)
set PYTHONIOENCODING=utf-8
python infrastructure/deploy_lambda.py \
  --bucket recobee-data-mayank-2025 \
  --test

# View logs
python infrastructure/deploy_lambda.py \
  --bucket recobee-data-mayank-2025 \
  --logs

# Teardown (cleanup all AWS resources)
python infrastructure/deploy_lambda.py \
  --bucket recobee-data-mayank-2025 \
  --teardown
```

### Cost Summary

| Resource | Usage | Cost |
|----------|-------|------|
| S3 | ~10 MB storage | ~$0.00 |
| Lambda | 1 invocation, 3243ms billed | ~$0.00 (free tier) |
| CloudWatch | Log storage | ~$0.00 |
| **Total** | | **~$0.00** |

---

## What Is Implemented vs Mocked

| Component | Status | Notes |
|-----------|--------|-------|
| TMDB ingestion | Implemented | Requires free TMDB API key |
| Validation | Implemented | Full field + type + dedup checks |
| Transformation | Implemented | All required fields extracted |
| Feature engineering | Implemented | All 7+ features with documented logic |
| MongoDB upserts | Implemented | Falls back gracefully if MongoDB unavailable |
| ML training | Implemented | 4 models + SHAP + metrics JSON |
| LLM summary | Implemented | Groq `openai/gpt-oss-20b` + Bedrock Claude 3 Haiku + deterministic mock fallback |
| Streamlit dashboard | Implemented | All 5 required views |
| Unit tests | Implemented | 20+ tests for validator + features |
| EDA visualizations | Implemented | 7 charts + 7 written insights (data/processed/eda_insights.txt) |
| S3 + Lambda | **DEPLOYED** | Proven via CloudWatch logs above |
| Step Functions | Designed | Full state machine in architecture/aws_design.md |
| SageMaker | Designed | Training job + registry design documented |
| Amazon Bedrock | Implemented | Claude 3 Haiku via boto3; requires AWS credentials and model access |
| SHAP explainability | Implemented | Requires `shap` package |
| RAG / embeddings | Designed | Architecture in buzz_summarizer.py |

---

