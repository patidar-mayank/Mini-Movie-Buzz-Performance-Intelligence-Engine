"""
AWS Full Deployment Script — Recobee Movie Intelligence
Sets up: S3 bucket + Lambda function + S3 trigger + IAM role + CloudWatch logs

Usage:
    python infrastructure/deploy_lambda.py --bucket recobee-data-mayank --deploy
    python infrastructure/deploy_lambda.py --bucket recobee-data-mayank --test
    python infrastructure/deploy_lambda.py --bucket recobee-data-mayank --teardown

Prerequisites:
    pip install boto3
    aws configure   (Access Key + Secret + region us-east-1)
"""
import argparse
import json
import os
import sys
import time
import zipfile
import io
from pathlib import Path

try:
    import boto3
    from botocore.exceptions import ClientError
except ImportError:
    print("ERROR: Run: pip install boto3")
    sys.exit(1)

LAMBDA_NAME   = "recobee-pipeline"
ROLE_NAME     = "recobee-lambda-role"
LOG_GROUP     = f"/aws/lambda/{LAMBDA_NAME}"
HANDLER       = "lambda_function.lambda_handler"
RUNTIME       = "python3.12"
TIMEOUT       = 300   # 5 minutes
MEMORY        = 512   # MB
LAMBDA_FILE   = Path(__file__).parent / "lambda_function.py"


def get_account_id(session):
    return session.client("sts").get_caller_identity()["Account"]


def get_region(session):
    return session.region_name or "us-east-1"


# ── IAM Role ─────────────────────────────────────────────────────────────────

def create_iam_role(iam, account_id):
    trust = json.dumps({
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "lambda.amazonaws.com"},
            "Action": "sts:AssumeRole"
        }]
    })
    try:
        role = iam.create_role(RoleName=ROLE_NAME, AssumeRolePolicyDocument=trust,
                               Description="Recobee Lambda execution role")
        role_arn = role["Role"]["Arn"]
        print(f"  IAM role created: {role_arn}")
    except ClientError as e:
        if e.response["Error"]["Code"] == "EntityAlreadyExists":
            role_arn = iam.get_role(RoleName=ROLE_NAME)["Role"]["Arn"]
            print(f"  IAM role exists: {role_arn}")
        else:
            raise

    # Attach policies
    for policy in [
        "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
        "arn:aws:iam::aws:policy/AmazonS3FullAccess",
    ]:
        try:
            iam.attach_role_policy(RoleName=ROLE_NAME, PolicyArn=policy)
        except ClientError:
            pass

    print("  Policies attached (S3 + CloudWatch Logs)")
    time.sleep(10)  # IAM propagation delay
    return role_arn


def delete_iam_role(iam):
    try:
        for policy in iam.list_attached_role_policies(RoleName=ROLE_NAME)["AttachedPolicies"]:
            iam.detach_role_policy(RoleName=ROLE_NAME, PolicyArn=policy["PolicyArn"])
        iam.delete_role(RoleName=ROLE_NAME)
        print(f"  IAM role deleted: {ROLE_NAME}")
    except ClientError as e:
        print(f"  WARNING: IAM role delete: {e.response['Error']['Message']}")


# ── S3 Bucket ─────────────────────────────────────────────────────────────────

def create_bucket(s3, bucket, region):
    try:
        if region == "us-east-1":
            s3.create_bucket(Bucket=bucket)
        else:
            s3.create_bucket(Bucket=bucket,
                             CreateBucketConfiguration={"LocationConstraint": region})
        s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration={
            "BlockPublicAcls": True, "IgnorePublicAcls": True,
            "BlockPublicPolicy": True, "RestrictPublicBuckets": True,
        })
        s3.put_bucket_versioning(Bucket=bucket,
                                 VersioningConfiguration={"Status": "Enabled"})
        print(f"  S3 bucket created: s3://{bucket}")
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
            print(f"  S3 bucket exists: s3://{bucket}")
        else:
            raise


def upload_raw_data(s3, bucket):
    raw_file = Path("data/raw/movies_raw.json")
    if not raw_file.exists():
        print("  WARNING: data/raw/movies_raw.json not found — run pipeline first")
        return False
    s3.upload_file(str(raw_file), bucket, "raw/movies_raw.json")
    size_kb = raw_file.stat().st_size / 1024
    print(f"  Uploaded data/raw/movies_raw.json → s3://{bucket}/raw/movies_raw.json ({size_kb:.1f} KB)")
    return True


def delete_bucket(s3, bucket):
    try:
        paginator = s3.get_paginator("list_object_versions")
        for page in paginator.paginate(Bucket=bucket):
            versions = page.get("Versions", []) + page.get("DeleteMarkers", [])
            if versions:
                s3.delete_objects(Bucket=bucket, Delete={
                    "Objects": [{"Key": v["Key"], "VersionId": v["VersionId"]} for v in versions]
                })
        s3.delete_bucket(Bucket=bucket)
        print(f"  S3 bucket deleted: s3://{bucket}")
    except ClientError as e:
        print(f"  WARNING: S3 delete: {e.response['Error']['Message']}")


# ── Lambda Function ───────────────────────────────────────────────────────────

def build_lambda_zip():
    """Package lambda_function.py + dependencies into a ZIP."""
    import subprocess
    import tempfile
    import shutil

    print("  Installing Linux-compatible dependencies into ZIP (this takes ~60s)...")

    # Create temp dir for dependencies
    tmp_dir = Path(tempfile.mkdtemp())
    pkg_dir = tmp_dir / "package"
    pkg_dir.mkdir()

    # Install Linux-compatible packages (manylinux) for Lambda
    deps = ["numpy", "pandas", "pymongo"]
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        *deps,
        "--target", str(pkg_dir),
        "--quiet",
        "--no-cache-dir",
        "--platform", "manylinux2014_x86_64",
        "--implementation", "cp",
        "--python-version", "3.12",
        "--only-binary=:all:",
    ])

    # Build ZIP: dependencies + lambda_function.py
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        # Add all dependency files
        for file_path in pkg_dir.rglob("*"):
            if file_path.is_file():
                arcname = file_path.relative_to(pkg_dir)
                zf.write(file_path, arcname)
        # Add lambda function
        zf.write(str(LAMBDA_FILE), "lambda_function.py")

    shutil.rmtree(tmp_dir)
    size_mb = len(zip_buffer.getvalue()) / (1024 * 1024)
    print(f"  ZIP built: {size_mb:.1f} MB")
    zip_buffer.seek(0)
    return zip_buffer.read()


def deploy_lambda(lam, s3, role_arn, bucket, mongo_uri=""):
    zip_bytes = build_lambda_zip()
    env_vars = {"BUCKET_NAME": bucket}
    if mongo_uri:
        env_vars["MONGO_URI"] = mongo_uri

    # Always upload via S3 to avoid timeout on large ZIPs
    zip_size_mb = len(zip_bytes) / (1024 * 1024)
    print(f"  Uploading ZIP ({zip_size_mb:.1f} MB) via S3...")
    s3.put_object(Bucket=bucket, Key="lambda/recobee-pipeline.zip", Body=zip_bytes)
    code_config = {"S3Bucket": bucket, "S3Key": "lambda/recobee-pipeline.zip"}
    print(f"  ZIP uploaded to s3://{bucket}/lambda/recobee-pipeline.zip")

    try:
        lam.get_function(FunctionName=LAMBDA_NAME)
        # Wait for any in-progress update to finish
        print("  Waiting for Lambda to be ready...")
        waiter = lam.get_waiter("function_updated_v2")
        waiter.wait(FunctionName=LAMBDA_NAME)
        lam.update_function_code(FunctionName=LAMBDA_NAME, **code_config)
        # Wait again after code update
        waiter.wait(FunctionName=LAMBDA_NAME)
        lam.update_function_configuration(
            FunctionName=LAMBDA_NAME,
            Timeout=TIMEOUT, MemorySize=MEMORY,
            Environment={"Variables": env_vars},
        )
        fn = lam.get_function(FunctionName=LAMBDA_NAME)["Configuration"]
        print(f"  Lambda updated: {fn['FunctionArn']}")
    except ClientError as e:
        if e.response["Error"]["Code"] == "ResourceNotFoundException":
            fn = lam.create_function(
                FunctionName=LAMBDA_NAME,
                Runtime=RUNTIME,
                Role=role_arn,
                Handler=HANDLER,
                Code=code_config,
                Timeout=TIMEOUT,
                MemorySize=MEMORY,
                Environment={"Variables": env_vars},
                Description="Recobee: validate + feature engineer movies_raw.json from S3",
            )
            print(f"  Lambda created: {fn['FunctionArn']}")
        else:
            raise

    # Wait for Lambda to be active
    print("  Waiting for Lambda to be Active...")
    waiter = lam.get_waiter("function_active_v2")
    waiter.wait(FunctionName=LAMBDA_NAME)
    return lam.get_function(FunctionName=LAMBDA_NAME)["Configuration"]["FunctionArn"]


def add_s3_trigger(s3, lam, bucket, fn_arn, account_id, region):
    """Add S3 → Lambda trigger on raw/movies_raw.json PutObject."""
    # Grant S3 permission to invoke Lambda
    try:
        lam.add_permission(
            FunctionName=LAMBDA_NAME,
            StatementId="S3InvokeLambda",
            Action="lambda:InvokeFunction",
            Principal="s3.amazonaws.com",
            SourceArn=f"arn:aws:s3:::{bucket}",
            SourceAccount=account_id,
        )
        print("  Lambda invoke permission granted to S3")
    except ClientError as e:
        if e.response["Error"]["Code"] == "ResourceConflictException":
            print("  Lambda permission already exists")
        else:
            raise

    # Set S3 bucket notification
    s3.put_bucket_notification_configuration(
        Bucket=bucket,
        NotificationConfiguration={
            "LambdaFunctionConfigurations": [{
                "LambdaFunctionArn": fn_arn,
                "Events": ["s3:ObjectCreated:*"],
                "Filter": {
                    "Key": {"FilterRules": [
                        {"Name": "prefix", "Value": "raw/"},
                        {"Name": "suffix", "Value": ".json"},
                    ]}
                },
            }]
        },
    )
    print(f"  S3 trigger set: s3://{bucket}/raw/*.json → Lambda:{LAMBDA_NAME}")


def delete_lambda(lam):
    try:
        lam.delete_function(FunctionName=LAMBDA_NAME)
        print(f"  Lambda deleted: {LAMBDA_NAME}")
    except ClientError as e:
        print(f"  WARNING: Lambda delete: {e.response['Error']['Message']}")


# ── CloudWatch Logs ───────────────────────────────────────────────────────────

def fetch_cloudwatch_logs(logs_client, limit=50):
    try:
        streams = logs_client.describe_log_streams(
            logGroupName=LOG_GROUP,
            orderBy="LastEventTime",
            descending=True,
            limit=3,
        )["logStreams"]

        if not streams:
            print("  WARNING: No log streams found yet — trigger Lambda first")
            return

        print(f"\nCloudWatch Logs — {LOG_GROUP}")
        print("=" * 70)
        for stream in streams:
            events = logs_client.get_log_events(
                logGroupName=LOG_GROUP,
                logStreamName=stream["logStreamName"],
                limit=limit,
                startFromHead=True,
            )["events"]
            for e in events:
                ts = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(e["timestamp"] / 1000))
                print(f"[{ts}] {e['message'].rstrip()}")
        print("=" * 70)
    except ClientError as e:
        print(f"  WARNING: CloudWatch: {e.response['Error']['Message']}")


def delete_log_group(logs_client):
    try:
        logs_client.delete_log_group(logGroupName=LOG_GROUP)
        print(f"  CloudWatch log group deleted: {LOG_GROUP}")
    except ClientError as e:
        print(f"  WARNING: Log group delete: {e.response['Error']['Message']}")


# ── Save deployment info ──────────────────────────────────────────────────────

def save_deployment_info(bucket, fn_arn, region):
    info = {
        "bucket": bucket,
        "lambda_function": LAMBDA_NAME,
        "lambda_arn": fn_arn,
        "region": region,
        "s3_trigger": f"s3://{bucket}/raw/*.json → {LAMBDA_NAME}",
        "cloudwatch_logs": LOG_GROUP,
        "console_s3": f"https://s3.console.aws.amazon.com/s3/buckets/{bucket}",
        "console_lambda": f"https://{region}.console.aws.amazon.com/lambda/home?region={region}#/functions/{LAMBDA_NAME}",
        "console_logs": f"https://{region}.console.aws.amazon.com/cloudwatch/home?region={region}#logsV2:log-groups/log-group/{LOG_GROUP.replace('/', '$252F')}",
    }
    Path("data/processed/aws_deployment.json").write_text(json.dumps(info, indent=2))
    return info


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Recobee AWS Lambda Deployment")
    parser.add_argument("--bucket", required=True, help="S3 bucket name (globally unique)")
    parser.add_argument("--deploy", action="store_true", help="Deploy everything")
    parser.add_argument("--skip-bucket", action="store_true", help="Skip S3 bucket creation (if already created manually)")
    parser.add_argument("--test", action="store_true", help="Upload raw data to trigger Lambda")
    parser.add_argument("--logs", action="store_true", help="Fetch CloudWatch logs")
    parser.add_argument("--teardown", action="store_true", help="Delete all AWS resources")
    parser.add_argument("--mongo-uri", default="", help="MongoDB Atlas URI (optional)")
    args = parser.parse_args()

    session = boto3.Session()
    region = get_region(session)
    account_id = get_account_id(session)
    s3_client = session.client("s3")
    lam_client = session.client("lambda")
    iam_client = session.client("iam")
    logs_client = session.client("logs")

    print(f"\nRecobee AWS Deployment")
    print(f"   Account: {account_id} | Region: {region} | Bucket: {args.bucket}\n")

    if args.teardown:
        print("Tearing down all resources...")
        delete_lambda(lam_client)
        delete_log_group(logs_client)
        delete_bucket(s3_client, args.bucket)
        delete_iam_role(iam_client)
        print("\nTeardown complete.")
        return

    if args.deploy:
        print("Step 1: IAM Role")
        role_arn = create_iam_role(iam_client, account_id)

        print("\nStep 2: S3 Bucket")
        if args.skip_bucket:
            print("  Skipping bucket creation (--skip-bucket)")
        else:
            create_bucket(s3_client, args.bucket, region)

        print("\nStep 3: Lambda Function")
        fn_arn = deploy_lambda(lam_client, s3_client, role_arn, args.bucket, args.mongo_uri)

        print("\nStep 4: S3 → Lambda Trigger")
        add_s3_trigger(s3_client, lam_client, args.bucket, fn_arn, account_id, region)

        info = save_deployment_info(args.bucket, fn_arn, region)
        print(f"\nDeployment complete!")
        print(f"   S3 Console:      {info['console_s3']}")
        print(f"   Lambda Console:  {info['console_lambda']}")
        print(f"   CloudWatch Logs: {info['console_logs']}")
        print(f"\nNow test it: python infrastructure/deploy_lambda.py --bucket {args.bucket} --test")

    if args.test:
        print("Uploading raw data to trigger Lambda...")
        uploaded = upload_raw_data(s3_client, args.bucket)
        if uploaded:
            print("  Waiting 15s for Lambda to execute...")
            time.sleep(15)
            print("\nFetching CloudWatch logs...")
            fetch_cloudwatch_logs(logs_client)
            # Check if processed file was created
            try:
                s3_client.head_object(Bucket=args.bucket, Key="processed/movies_processed.csv")
                print(f"\n  processed/movies_processed.csv exists in S3 — Lambda ran successfully!")
                s3_client.head_object(Bucket=args.bucket, Key="processed/pipeline_summary.json")
                summary_obj = s3_client.get_object(Bucket=args.bucket, Key="processed/pipeline_summary.json")
                summary = json.loads(summary_obj["Body"].read())
                print(f"  Pipeline Summary:")
                for k, v in summary.items():
                    print(f"     {k}: {v}")
            except ClientError:
                print("  WARNING: Processed file not found yet — check CloudWatch logs above")

    if args.logs:
        fetch_cloudwatch_logs(logs_client)


if __name__ == "__main__":
    main()
