"""
AWS S3 Deployment Script — Recobee Movie Intelligence
Uploads processed data + model artifacts to S3 (free tier).

Prerequisites:
    pip install boto3
    aws configure   (set Access Key, Secret, region=us-east-1)

Usage:
    python deploy_to_aws.py --bucket YOUR_BUCKET_NAME
    python deploy_to_aws.py --bucket YOUR_BUCKET_NAME --create-bucket

Teardown:
    python deploy_to_aws.py --bucket YOUR_BUCKET_NAME --teardown
"""
import argparse
import json
import sys
from pathlib import Path

try:
    import boto3
    from botocore.exceptions import ClientError, NoCredentialsError
except ImportError:
    print("ERROR: boto3 not installed. Run: pip install boto3")
    sys.exit(1)

UPLOAD_FILES = [
    ("data/raw/movies_raw.json",           "raw/movies_raw.json"),
    ("data/processed/movies_processed.csv","processed/movies_processed.csv"),
    ("data/processed/buzz_model.pkl",      "models/buzz_model.pkl"),
    ("data/processed/model_metrics.json",  "models/model_metrics.json"),
]


def get_client():
    try:
        return boto3.client("s3")
    except NoCredentialsError:
        print("ERROR: AWS credentials not found. Run: aws configure")
        sys.exit(1)


def create_bucket(s3, bucket: str, region: str = "us-east-1"):
    try:
        if region == "us-east-1":
            s3.create_bucket(Bucket=bucket)
        else:
            s3.create_bucket(
                Bucket=bucket,
                CreateBucketConfiguration={"LocationConstraint": region},
            )
        # Block all public access
        s3.put_public_access_block(
            Bucket=bucket,
            PublicAccessBlockConfiguration={
                "BlockPublicAcls": True,
                "IgnorePublicAcls": True,
                "BlockPublicPolicy": True,
                "RestrictPublicBuckets": True,
            },
        )
        # Enable versioning for model artifacts
        s3.put_bucket_versioning(
            Bucket=bucket,
            VersioningConfiguration={"Status": "Enabled"},
        )
        print(f"Bucket created: s3://{bucket}")
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
            print(f"Bucket already exists: s3://{bucket}")
        else:
            print(f"ERROR: Failed to create bucket: {e}")
            sys.exit(1)


def upload_files(s3, bucket: str):
    print(f"\nUploading files to s3://{bucket}/")
    uploaded = []
    for local_path, s3_key in UPLOAD_FILES:
        path = Path(local_path)
        if not path.exists():
            print(f"  WARNING: Skipping {local_path} — file not found")
            continue
        try:
            s3.upload_file(str(path), bucket, s3_key)
            size_kb = path.stat().st_size / 1024
            print(f"  {local_path} → s3://{bucket}/{s3_key}  ({size_kb:.1f} KB)")
            uploaded.append(s3_key)
        except ClientError as e:
            print(f"  ERROR: Failed to upload {local_path}: {e}")

    return uploaded


def verify_uploads(s3, bucket: str, uploaded: list):
    print(f"\nVerifying uploads in s3://{bucket}/")
    response = s3.list_objects_v2(Bucket=bucket)
    objects = {obj["Key"]: obj["Size"] for obj in response.get("Contents", [])}
    for key in uploaded:
        if key in objects:
            print(f"  {key}  ({objects[key] / 1024:.1f} KB)")
        else:
            print(f"  ERROR: NOT FOUND: {key}")


def save_deployment_manifest(bucket: str, uploaded: list, region: str):
    manifest = {
        "bucket": bucket,
        "region": region,
        "files": [f"s3://{bucket}/{k}" for k in uploaded],
        "console_url": f"https://s3.console.aws.amazon.com/s3/buckets/{bucket}",
    }
    Path("data/processed/deployment_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print(f"\nDeployment manifest saved → data/processed/deployment_manifest.json")
    return manifest


def teardown(s3, bucket: str):
    print(f"\nTearing down s3://{bucket}/")
    try:
        # Delete all object versions first
        paginator = s3.get_paginator("list_object_versions")
        for page in paginator.paginate(Bucket=bucket):
            versions = page.get("Versions", []) + page.get("DeleteMarkers", [])
            if versions:
                s3.delete_objects(
                    Bucket=bucket,
                    Delete={"Objects": [{"Key": v["Key"], "VersionId": v["VersionId"]} for v in versions]},
                )
        s3.delete_bucket(Bucket=bucket)
        print(f"  Bucket deleted: s3://{bucket}")
    except ClientError as e:
        print(f"  ERROR: Teardown failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Deploy Recobee artifacts to AWS S3")
    parser.add_argument("--bucket", required=True, help="S3 bucket name (must be globally unique)")
    parser.add_argument("--region", default="us-east-1", help="AWS region (default: us-east-1)")
    parser.add_argument("--create-bucket", action="store_true", help="Create the bucket if it doesn't exist")
    parser.add_argument("--teardown", action="store_true", help="Delete bucket and all contents")
    args = parser.parse_args()

    s3 = get_client()

    if args.teardown:
        teardown(s3, args.bucket)
        return

    if args.create_bucket:
        create_bucket(s3, args.bucket, args.region)

    uploaded = upload_files(s3, args.bucket)
    if uploaded:
        verify_uploads(s3, args.bucket, uploaded)
        manifest = save_deployment_manifest(args.bucket, uploaded, args.region)
        print(f"\nDeployment complete!")
        print(f"   Console: {manifest['console_url']}")
        print(f"\nTeardown when done: python deploy_to_aws.py --bucket {args.bucket} --teardown")
    else:
        print("\nWARNING: No files uploaded.")


if __name__ == "__main__":
    main()
