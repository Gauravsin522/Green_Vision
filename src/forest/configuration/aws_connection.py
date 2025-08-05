import boto3
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class S3Client:
    """
    A singleton-style wrapper for AWS S3 client and resource initialization.

    Attributes:
        s3_client (boto3.client): A shared S3 client instance.
        s3_resource (boto3.resource): A shared S3 resource instance.
    """
    s3_client = None
    s3_resource = None

    def __init__(self, region_name: str = os.getenv("AWS_DEFAULT_REGION", "us-east-1")) -> None:
        """
        Initializes the S3Client instance by creating boto3 client and resource objects.

        Args:
            region_name (str): AWS region to connect to. Defaults to 'us-east-1' if not set.

        Raises:
            Exception: If required environment variables are missing.
        """
        try:
            # Initialize only once (singleton pattern)
            if S3Client.s3_resource is None or S3Client.s3_client is None:
                access_key_id = os.getenv("AWS_ACCESS_KEY_ID")
                secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY")

                if not access_key_id:
                    raise Exception("Environment Variable: AWS_ACCESS_KEY_ID is not set")
                if not secret_access_key:
                    raise Exception("Environment Variable: AWS_SECRET_ACCESS_KEY is not set")

                # Create S3 resource and client
                S3Client.s3_resource = boto3.resource(
                    "s3",
                    aws_access_key_id=access_key_id,
                    aws_secret_access_key=secret_access_key,
                    region_name=region_name
                )
                S3Client.s3_client = boto3.client(
                    "s3",
                    aws_access_key_id=access_key_id,
                    aws_secret_access_key=secret_access_key,
                    region_name=region_name
                )

            # Assign to instance attributes
            self.s3_resource = S3Client.s3_resource
            self.s3_client = S3Client.s3_client

        except Exception as e:
            raise Exception(f"Failed to initialize S3Client: {str(e)}")
