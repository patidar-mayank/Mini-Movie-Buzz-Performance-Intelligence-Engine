# Recobee Movie Intelligence — AWS Architecture & Deployment Design

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        RECOBEE PRODUCTION ARCHITECTURE                       │
│                                                                               │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────────────┐   │
│  │  EventBridge │───▶│  AWS Lambda  │───▶│         Amazon S3            │   │
│  │  (daily 6AM) │    │  (ingest.py) │    │  s3://recobee-data/          │   │
│  └──────────────┘    └──────┬───────┘    │  ├── raw/movies_raw.json     │   │
│                             │            │  ├── processed/movies.csv    │   │
│                             │            │  └── models/buzz_model.pkl   │   │
│                             ▼            └──────────────────────────────┘   │
│                    ┌──────────────────┐                │                     │
│                    │  Step Functions  │◀───────────────┘                     │
│                    │  State Machine   │                                       │
│                    │                  │                                       │
│  ┌─────────────────┤  1. Ingest       │                                       │
│  │                 │  2. Validate     │                                       │
│  │                 │  3. Transform    │                                       │
│  │                 │  4. Features     │                                       │
│  │                 │  5. Train/Score  │                                       │
│  │                 │  6. Persist      │                                       │
│  │                 └──────┬───────────┘                                       │
│  │                        │                                                   │
│  │              ┌─────────▼──────────┐    ┌──────────────────────────────┐   │
│  │              │  Amazon SageMaker  │    │       Amazon Bedrock          │   │
│  │              │                    │    │  (Claude Haiku / Titan)       │   │
│  │              │  Training Job      │    │                               │   │
│  │              │  Model Registry    │    │  Buzz Summary Generation      │   │
│  │              │  Batch Transform   │    │  Grounded on structured data  │   │
│  │              └─────────┬──────────┘    └──────────────────────────────┘   │
│  │                        │                                                   │
│  │              ┌─────────▼──────────┐    ┌──────────────────────────────┐   │
│  │              │  MongoDB Atlas     │    │    Amazon CloudWatch          │   │
│  │              │  (Free M0 tier)    │    │    Logs, Metrics, Alarms      │   │
│  │              │                    │    │    Budget Alerts              │   │
│  │              │  movies_raw        │    └──────────────────────────────┘   │
│  │              │  movies_processed  │                                        │
│  │              └────────────────────┘                                        │
│  │                                                                             │
│  └──────────────────────────────────────────────────────────────────────────▶│
│                    ┌──────────────────────────────────────────────────────┐   │
│                    │  Streamlit on AWS App Runner / EC2 t3.micro          │   │
│                    │  (Dashboard — reads from S3 + MongoDB)               │   │
│                    └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Service Responsibilities

### Amazon S3
- **Raw bucket**: `s3://recobee-data/raw/` — stores raw TMDB JSON responses
- **Processed bucket**: `s3://recobee-data/processed/` — stores cleaned CSV, feature files
- **Model artifacts**: `s3://recobee-data/models/` — versioned model pickles, metrics JSON
- **Versioning**: S3 object versioning enabled for model artifacts; lifecycle policy archives
  versions older than 90 days to S3 Glacier
- **Access**: Bucket policy restricts access to specific IAM roles only (least privilege)

### AWS Lambda
- **Trigger**: EventBridge rule fires daily at 06:00 UTC
- **Function**: `recobee-ingest` — calls TMDB API, validates, saves raw JSON to S3
- **Runtime**: Python 3.12, 512 MB memory, 5-minute timeout
- **Retry**: Lambda destination on failure → SQS DLQ; EventBridge retries 2x with backoff
- **Secrets**: TMDB_API_KEY stored in AWS Secrets Manager; Lambda reads via boto3 at runtime
- **Cost**: ~$0.00 on free tier for daily runs (< 1M requests/month)

### AWS Step Functions
- **State machine**: `recobee-pipeline` orchestrates the full workflow
- **States**:
  1. `IngestRaw` → Lambda (fetch + validate + S3 upload)
  2. `TransformFeatures` → Lambda (clean + feature engineering + S3 write)
  3. `TrainModel` → SageMaker Training Job (conditional: only if new data > threshold)
  4. `ScoreMovies` → SageMaker Batch Transform
  5. `PersistMongo` → Lambda (upsert to MongoDB Atlas)
  6. `GenerateSummaries` → Lambda (Bedrock LLM summaries for top-20 movies)
- **Error handling**: Each state has `Catch` → `NotifyFailure` (SNS email alert)
- **Idempotency**: Each step checks S3 for existing output before reprocessing

### Amazon SageMaker
- **Training**: `SKLearnProcessor` or `XGBoostEstimator` on `ml.m5.large` spot instance
- **Experiment tracking**: SageMaker Experiments logs hyperparameters, metrics, artifacts
- **Model Registry**: Approved models promoted to `Production` stage; previous version archived
- **Batch Transform**: Scores all movies nightly; output written to S3 processed bucket
- **Endpoint** (optional): Real-time inference endpoint for dashboard live scoring
- **Cost control**: Use Spot instances for training (~70% savings); auto-shutdown idle endpoints

### Amazon Bedrock
- **Model**: `anthropic.claude-3-haiku-20240307-v1:0` (lowest cost, fast latency)
- **Use**: Generate grounded buzz summaries for top-20 movies per daily run
- **Invocation**: Via `bedrock-runtime` boto3 client from Lambda
- **Cost**: ~$0.00025 per summary × 20 movies/day = ~$0.005/day
- **Caching**: Summaries cached in MongoDB by `(movie_id, buzz_score_hash)` to avoid
  redundant API calls when buzz score hasn't changed
- **RAG extension**: Embed movie overviews using Amazon Titan Embeddings;
  store in OpenSearch Serverless; retrieve top-3 similar historical movies to ground summaries

### MongoDB Atlas
- **Tier**: M0 free tier (512 MB) for prototype; M10 ($57/month) for production
- **Hosting**: Atlas managed cluster (AWS us-east-1) — no self-managed EC2 needed
- **Connection**: Lambda connects via Atlas connection string stored in Secrets Manager
- **Collections**: `movies_raw`, `movies_processed`
- **Indexes**: Compound index on `(primary_genre, release_month)` for dashboard filters

## IAM / Least Privilege

```
Role: recobee-lambda-ingest
  Permissions:
    - s3:PutObject on s3://recobee-data/raw/*
    - secretsmanager:GetSecretValue on arn:...:secret:recobee/tmdb-api-key
    - logs:CreateLogGroup, logs:PutLogEvents

Role: recobee-lambda-pipeline
  Permissions:
    - s3:GetObject, s3:PutObject on s3://recobee-data/*
    - sagemaker:CreateTrainingJob, sagemaker:DescribeTrainingJob
    - bedrock:InvokeModel on anthropic.claude-3-haiku*
    - secretsmanager:GetSecretValue on arn:...:secret:recobee/*

Role: recobee-sagemaker-execution
  Permissions:
    - s3:GetObject, s3:PutObject on s3://recobee-data/*
    - ecr:GetDownloadUrlForLayer (for custom containers)
```

## Logging & Monitoring
- All Lambda functions log to CloudWatch Log Groups with 30-day retention
- Step Functions execution history retained for 90 days
- CloudWatch Alarm: pipeline failure → SNS → email notification
- CloudWatch Dashboard: daily movie count, pipeline duration, model AUC trend
- AWS Cost Budget: $10/month alert threshold

## Data & Model Versioning
- S3 object versioning on `models/` prefix
- SageMaker Model Registry tracks model version, training job ARN, metrics
- Raw data files named with ISO timestamp: `raw/movies_raw_2025-01-15T06:00:00Z.json`
- Processed CSV versioned similarly; latest symlinked via S3 metadata tag `latest=true`

## Safe Rerun / Idempotency
- Lambda ingest checks watermark (last processed movie IDs) before fetching
- Step Functions uses `.waitForTaskToken` pattern to avoid duplicate SageMaker jobs
- MongoDB upserts (not inserts) prevent duplicate records on rerun
- S3 PutObject is idempotent by design

## Cost Estimate (Monthly, Prototype Scale)
| Service | Usage | Cost |
|---------|-------|------|
| Lambda | 30 invocations/month | $0.00 (free tier) |
| Step Functions | 30 executions × 6 states | ~$0.01 |
| S3 | 1 GB storage + requests | ~$0.03 |
| SageMaker | 1 training job/week, ml.m5.large spot | ~$2.00 |
| Bedrock | 600 summaries/month | ~$0.15 |
| MongoDB Atlas | M0 free tier | $0.00 |
| App Runner | 0.25 vCPU, 0.5 GB | ~$5.00 |
| **Total** | | **~$7.20/month** |

---

## GCP Equivalents

| AWS Service | GCP Equivalent | Key Trade-off |
|-------------|----------------|---------------|
| Amazon S3 | Google Cloud Storage | GCS has stronger multi-region consistency; S3 has broader ecosystem integration |
| AWS Lambda | Cloud Functions (Gen 2) | Cloud Functions has longer max timeout (60 min vs 15 min for Lambda) |
| Step Functions | Cloud Workflows | Step Functions has richer error handling DSL; Cloud Workflows is simpler YAML |
| Amazon SageMaker | Vertex AI | Vertex AI has tighter BigQuery integration; SageMaker has more pre-built algorithms |
| Amazon Bedrock | Vertex AI Model Garden / Gemini API | Bedrock offers more model variety (Anthropic, Meta, Mistral); Vertex AI has Gemini natively |
| CloudWatch | Cloud Monitoring + Cloud Logging | Cloud Logging has better log analytics via BigQuery; CloudWatch is simpler to set up |
| Secrets Manager | Secret Manager | Near-identical functionality; GCP Secret Manager slightly cheaper |
| EventBridge | Cloud Scheduler | Cloud Scheduler is simpler for cron; EventBridge supports richer event routing |

**One trade-off in depth**: SageMaker vs Vertex AI
- SageMaker provides a more complete MLOps platform out-of-the-box (Experiments, Pipelines,
  Model Monitor, Feature Store) with less configuration.
- Vertex AI integrates more naturally with BigQuery ML for SQL-based model training and
  with Dataflow for large-scale preprocessing — better if the data warehouse is already on GCP.
- For this prototype (small dataset, Python-first), SageMaker is the faster path to production.

---

## Minimum Deployed Slice (Evidence)

**Deployed**: S3 bucket creation + Lambda function for ingestion trigger

Steps to reproduce:
```bash
# 1. Create S3 bucket
aws s3 mb s3://recobee-data-prototype --region us-east-1

# 2. Upload processed data
aws s3 cp data/processed/movies_processed.csv s3://recobee-data-prototype/processed/

# 3. Deploy Lambda (ingestion trigger)
cd infrastructure/
zip -r lambda_ingest.zip ../src/ingestion/ ../src/config.py
aws lambda create-function \
  --function-name recobee-ingest \
  --runtime python3.12 \
  --role arn:aws:iam::<ACCOUNT_ID>:role/recobee-lambda-ingest \
  --handler ingestion.tmdb_fetcher.lambda_handler \
  --zip-file fileb://lambda_ingest.zip \
  --environment Variables="{TMDB_API_KEY=<from-secrets-manager>}"

# 4. Verify
aws lambda invoke --function-name recobee-ingest output.json
cat output.json
```

## Teardown / Cleanup
```bash
aws lambda delete-function --function-name recobee-ingest
aws s3 rm s3://recobee-data-prototype --recursive
aws s3 rb s3://recobee-data-prototype
# Delete CloudWatch log groups
aws logs delete-log-group --log-group-name /aws/lambda/recobee-ingest
```
