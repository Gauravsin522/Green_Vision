import boto3
import os
import logging
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Initialize logging with emoji symbols and clean formatting
logging.basicConfig(
    format='[%(asctime)s] ⚙️ %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

class S3Client:
    """
    ✅ Singleton-style wrapper for AWS S3 client and resource initialization.

    This class ensures that only one instance of the boto3 S3 client and resource 
    is initialized and reused across your application to prevent redundant connections.

    Attributes:
        s3_client (boto3.client): Shared S3 client instance.
        s3_resource (boto3.resource): Shared S3 resource instance.
    """

    # Class-level shared clients (singleton)
    s3_client = None
    s3_resource = None

    def __init__(self, region_name: str = os.getenv("AWS_DEFAULT_REGION", "us-east-1")) -> None:
        """
        ✅ Initializes the S3Client instance by creating boto3 client and resource objects.

        Args:
            region_name (str): AWS region to connect to. Defaults to 'us-east-1'.

        Raises:
            Exception: If required environment variables are missing.
        """
        try:
            # Initialize only once (Singleton logic)
            if S3Client.s3_resource is None or S3Client.s3_client is None:

                access_key_id = os.getenv("AWS_ACCESS_KEY_ID")
                secret_access_key = os.getenv("AWS_SECRET_ACCESS_KEY")

                if not access_key_id:
                    logger.error("❌ Missing AWS_ACCESS_KEY_ID in environment.")
                    raise Exception("Environment Variable: AWS_ACCESS_KEY_ID is not set")

                if not secret_access_key:
                    logger.error("❌ Missing AWS_SECRET_ACCESS_KEY in environment.")
                    raise Exception("Environment Variable: AWS_SECRET_ACCESS_KEY is not set")

                # Initialize S3 resource
                logger.info("🔐 Initializing AWS S3 resource and client...")
                S3Client.s3_resource = boto3.resource(
                    "s3",
                    aws_access_key_id=access_key_id,
                    aws_secret_access_key=secret_access_key,
                    region_name=region_name
                )

                # Initialize S3 client
                S3Client.s3_client = boto3.client(
                    "s3",
                    aws_access_key_id=access_key_id,
                    aws_secret_access_key=secret_access_key,
                    region_name=region_name
                )

                logger.info("✅ AWS S3 client and resource initialized successfully.")

            # Assign class instances to object attributes
            self.s3_resource = S3Client.s3_resource
            self.s3_client = S3Client.s3_client

        except Exception as e:
            logger.critical(f"🔥 Failed to initialize S3Client: {str(e)}")
            raise Exception(f"Failed to initialize S3Client: {str(e)}")
