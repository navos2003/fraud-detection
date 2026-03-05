"""
aws_helper.py
─────────────
Handles uploading the BankSim CSV to S3 and downloading it back.

SETUP:
1. pip install boto3
2. Configure AWS CLI: aws configure
   (enter your Access Key ID, Secret Access Key, region)
3. Create an S3 bucket in the AWS Console
4. Replace BUCKET_NAME below with your bucket name
5. Run: python aws_helper.py
"""

import boto3
import pandas as pd
import io
import os

BUCKET_NAME = "bank-sim-bucket"          # ← change this
FILE_KEY    = "bank-sim-bucket/banksim_1.csv"       # path inside the bucket


def upload_to_s3(local_path: str):
    """Upload a local CSV file to S3."""
    s3 = boto3.client("s3")
    s3.upload_file(local_path, BUCKET_NAME, FILE_KEY)
    print(f"✅ Uploaded {local_path} → s3://{BUCKET_NAME}/{FILE_KEY}")


def load_from_s3() -> pd.DataFrame:
    """Download CSV from S3 and return as a DataFrame."""
    s3  = boto3.client("s3")
    obj = s3.get_object(Bucket=BUCKET_NAME, Key=FILE_KEY)
    df  = pd.read_csv(io.BytesIO(obj["Body"].read()))
    print(f"✅ Loaded {len(df):,} rows from s3://{BUCKET_NAME}/{FILE_KEY}")
    return df


def save_results_to_s3(df: pd.DataFrame):
    """Upload flagged results back to S3."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    boto3.client("s3").put_object(
        Bucket=BUCKET_NAME,
        Key="banksim_1/flagged_transactions.csv",
        Body=buffer.getvalue()
    )
    print("✅ Flagged results saved to S3")


if __name__ == "__main__":
    csv_path = r"C:\Users\fazen\OneDrive\Desktop\BankSim\banksim_1.csv"

    # Step 1: Upload CSV to S3
    if os.path.exists(csv_path):
        upload_to_s3(csv_path)
    else:
        print(f"⚠️  File not found: {csv_path}")
        exit()

    # Step 2: Load it back from S3
    df = load_from_s3()
    print(df.head())

    # Step 3: Run a simple fraud filter and save results back to S3
    flagged = df[df["fraud"] == 1]
    print(f"💾 Saving {len(flagged):,} flagged transactions back to S3...")
    save_results_to_s3(flagged)
    print("✅ Full pipeline complete.")
