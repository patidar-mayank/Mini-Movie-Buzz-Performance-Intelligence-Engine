# Recobee Movie Intelligence — Project Workflow Diagram

```mermaid
flowchart TD
    %% ─── DATA SOURCES ───────────────────────────────────────────
    TMDB(["TMDB API\n/movie/popular\n/movie/top_rated\n/movie/{id}+credits+videos"])
    YT(["YouTube Data API v3\nvideos.list\nviewCount + likeCount"])

    %% ─── INGESTION LAYER ────────────────────────────────────────
    subgraph INGEST ["A. Ingestion Layer  (src/ingestion/)"]
        direction TB
        TF["tmdb_fetcher.py\nfetch_all_movies()"]
        YF["youtube_fetcher.py\nenrich_movies_with_youtube()"]
        VAL["validator.py\nvalidate_batch()\nrequired fields\n type checks\n deduplication"]
        PERS["persistence.py\nsave_raw()\ndata/raw/movies_raw.json"]
    end

    %% ─── TRANSFORMATION ─────────────────────────────────────────
    subgraph TRANSFORM ["B. Transformation  (src/transformation/)"]
        CLN["cleaner.py\ntransform_batch()\n• flatten TMDB dict\n• extract cast / director / genre\n• attach real YT views & likes\n• source = TMDB+YouTube"]
    end

    %% ─── FEATURE ENGINEERING ────────────────────────────────────
    subgraph FEATURES ["C. Feature Engineering  (src/features/)"]
        direction TB
        FE1["add_release_features()\nrelease_month · release_year\nis_holiday_release"]
        FE2["add_engagement_rate()\ntrailer_likes / trailer_views\n(real YouTube stats)"]
        FE3["add_star_power()\ncast frequency proxy\nnormalized 0–1"]
        FE4["add_genre_features()\nprimary_genre · genre_count"]
        FE5["add_budget_tier()\nUnknown / Low / Mid / High"]
        FE6["add_buzz_score()\n0.35×popularity\n+0.25×log(votes)\n+0.20×rating\n+0.20×log(YT views)"]
        FE7["add_buzz_label()\nHigh ≥ 0.5 · Low < 0.5"]
    end

    %% ─── STORAGE ────────────────────────────────────────────────
    subgraph STORAGE ["D. Data Storage"]
        direction LR
        RAW_JSON[("data/raw/\nmovies_raw.json")]
        PROC_CSV[("data/processed/\nmovies_processed.csv")]
        MONGO_RAW[("MongoDB\nmovies_raw collection")]
        MONGO_PROC[("MongoDB\nmovies_processed collection")]
    end

    %% ─── ML MODEL ───────────────────────────────────────────────
    subgraph ML ["E. Classical ML  (src/models/)"]
        direction TB
        PREP["prepare_data()\nencode features\npre-release only"]
        SPLIT["train_test_split()\n80% train · 20% test\nstratified"]
        MODELS["Models Trained\n1. DummyClassifier baseline\n2. LogisticRegression\n3. RandomForest\n4. XGBoost"]
        EVAL["Evaluation\nROC-AUC · CV-AUC\nClassification Report\nConfusion Matrix"]
        SHAP["Explainability\nSHAP / Feature Importance\nCoefficients"]
        ARTIFACT[("data/processed/\nbuzz_model.pkl\nmodel_metrics.json")]
    end

    %% ─── LLM ────────────────────────────────────────────────────
    subgraph LLM ["F. LLM Component  (src/llm/)"]
        direction TB
        SANITIZE["sanitize inputs\ntruncate overview\nremove injection patterns"]
        PROMPT["Build Prompt\nSYSTEM + structured metrics"]
        GROQ["Groq API\nopenai/gpt-oss-20b"]
        BEDROCK["AWS Bedrock\nClaude 3 Haiku\n(production)"]
        MOCK["Mock Fallback\ndeterministic template\n(no key needed)"]
        QC["Quality Checks\nlength 50–500 chars\nnumeric grounding"]
        SUMMARY["Buzz Summary\nfor marketing team"]
    end

    %% ─── DASHBOARD ──────────────────────────────────────────────
    subgraph DASH ["G. Streamlit Dashboard  (dashboard/app.py)"]
        direction TB
        T1["Tab 1\nBuzz Leaderboard\nTop-N movies"]
        T2["Tab 2\nEDA & Insights\n5 charts · 7 insights"]
        T3["Tab 3\nGenre Analysis\nHoliday comparison"]
        T4["Tab 4\nMovie Detail\nRadar chart + AI summary"]
        T5["Tab 5\nML Model\nFeature importance"]
    end

    %% ─── AWS CLOUD ───────────────────────────────────────────────
    subgraph AWS ["H. AWS Production Architecture"]
        direction LR
        S3["Amazon S3\nraw/ · processed/ · models/"]
        LAMBDA["AWS Lambda\ndaily ingest trigger"]
        STEPFN["Step Functions\norchestrate pipeline"]
        SAGEMAKER["Amazon SageMaker\ntrain · score · registry"]
        BEDROCK_PROD["Amazon Bedrock\nClaude Haiku summaries"]
        CW["CloudWatch\nlogs · alarms · budget"]
    end

    %% ─── CONNECTIONS ─────────────────────────────────────────────

    TMDB --> TF
    TF --> YF
    YT --> YF
    YF --> VAL
    VAL -->|valid records| PERS
    VAL -->|invalid → logged| RAW_JSON
    PERS --> RAW_JSON
    PERS --> MONGO_RAW

    RAW_JSON --> CLN
    CLN --> FE1 --> FE2 --> FE3 --> FE4 --> FE5 --> FE6 --> FE7

    FE7 --> PROC_CSV
    FE7 --> MONGO_PROC

    PROC_CSV --> PREP
    PREP --> SPLIT --> MODELS --> EVAL --> SHAP --> ARTIFACT

    PROC_CSV --> SANITIZE
    SANITIZE --> PROMPT
    PROMPT --> GROQ
    PROMPT -.->|if no key| MOCK
    GROQ --> QC
    BEDROCK -.->|production| QC
    QC -->|pass| SUMMARY
    QC -->|fail| MOCK --> SUMMARY

    PROC_CSV --> T1 & T2 & T3 & T4 & T5
    ARTIFACT --> T5
    SUMMARY --> T4

    PROC_CSV -.->|upload| S3
    LAMBDA -.->|triggers| STEPFN
    STEPFN -.->|orchestrates| SAGEMAKER
    STEPFN -.->|invokes| BEDROCK_PROD
    SAGEMAKER -.->|artifacts| S3
    LAMBDA -.->|logs| CW

    %% ─── STYLES ──────────────────────────────────────────────────
    classDef source fill:#1a1a2e,stroke:#e94560,color:#fff,font-weight:bold
    classDef ingest fill:#16213e,stroke:#0f3460,color:#fff
    classDef transform fill:#0f3460,stroke:#533483,color:#fff
    classDef feature fill:#533483,stroke:#e94560,color:#fff
    classDef storage fill:#2d6a4f,stroke:#52b788,color:#fff
    classDef ml fill:#1b4332,stroke:#52b788,color:#fff
    classDef llm fill:#7b2d8b,stroke:#c77dff,color:#fff
    classDef dash fill:#023e8a,stroke:#48cae4,color:#fff
    classDef aws fill:#ff6b00,stroke:#ffd60a,color:#000,font-weight:bold

    class TMDB,YT source
    class TF,YF,VAL,PERS ingest
    class CLN transform
    class FE1,FE2,FE3,FE4,FE5,FE6,FE7 feature
    class RAW_JSON,PROC_CSV,MONGO_RAW,MONGO_PROC storage
    class PREP,SPLIT,MODELS,EVAL,SHAP,ARTIFACT ml
    class SANITIZE,PROMPT,GROQ,BEDROCK,MOCK,QC,SUMMARY llm
    class T1,T2,T3,T4,T5 dash
    class S3,LAMBDA,STEPFN,SAGEMAKER,BEDROCK_PROD,CW aws
```

---

## Legend

| Color | Layer |
|-------|-------|
| Dark Navy | Data Sources (TMDB + YouTube) |
| Deep Blue | Ingestion Layer |
| Purple-Blue | Transformation |
| Purple | Feature Engineering |
| Dark Green | Storage (Files + MongoDB) |
| Forest Green | ML Model |
| Violet | LLM Component |
| Ocean Blue | Streamlit Dashboard |
| Orange | AWS Cloud Architecture |

---
