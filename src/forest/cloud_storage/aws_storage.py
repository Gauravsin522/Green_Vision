from src.forest.exception import ForestException
from src.forest.logger import logging
import boto3
from src.forest.configuration.aws_connection import S3Client
from io import StringIO
from typing import Union, List
import os, sys
from mypy_boto_s3.service_resource import Bucket  # type: ignore
from botocore.exceptions import ClientError
from pandas import DataFrame, read_csv
import pickle

class SimpleStorageService:
    """
    A class to handle operations with Amazon S3 including:
    - Uploading/downloading files
    - Reading objects
    - Managing folders
    - Reading CSVs and models
    """

    def __init__(self):
        """
        Initializes the S3 client and resource using S3Client wrapper.
        """
        s3_client = S3Client()
        self.s3_resource = s3_client.s3_resource
        self.s3_client = s3_client.s3_client

    def s3_key_path_available(self, bucket_name: str, s3_key: str) -> bool:
        """
        Check if a specific key exists in the given S3 bucket.

        Args:
            bucket_name (str): Name of the S3 bucket.
            s3_key (str): Key path to check.

        Returns:
            bool: True if the key exists, False otherwise.
        """
        try:
            bucket = self.get_bucket(bucket_name)
            file_objects = [file_object for file_object in bucket.objects.filter(Prefix=s3_key)]
            return len(file_objects) > 0
        except Exception as e:
            raise ForestException(e, sys)

    @staticmethod
    def read_object(object_name: object, decode: bool = True, make_readable: bool = False) -> Union[StringIO, str]:
        """
        Read contents of an S3 object.

        Args:
            object_name (object): S3 object to read from.
            decode (bool): Whether to decode the content. Default is True.
            make_readable (bool): Currently unused.

        Returns:
            Union[StringIO, str]: Decoded content of the object.
        """
        logging.info("📖 Entered read_object method")
        try:
            if object_name is None:
                raise ForestException(Exception("❌ Object is None"), sys)

            if isinstance(object_name, list):
                if len(object_name) > 0:
                    object_name = object_name[0]
                else:
                    raise ForestException(Exception("❌ Empty list of objects provided"), sys)

            if not hasattr(object_name, 'get'):
                raise ForestException(Exception(f"❌ Object of type {type(object_name)} has no 'get' method"), sys)

            response = object_name.get()
            if not response or "Body" not in response:
                raise ForestException(Exception("❌ Invalid response from S3 object"), sys)

            content = response["Body"].read()

            if decode:
                content = StringIO(content.decode())
            logging.info("✅ Successfully read object")
            return content

        except Exception as e:
            logging.error(f"❌ Error in read_object: {str(e)}")
            raise ForestException(e, sys) from e

    def get_bucket(self, bucket_name: str) -> Bucket:
        """
        Retrieve a Bucket object from S3.

        Args:
            bucket_name (str): Name of the bucket.

        Returns:
            Bucket: boto3 Bucket object.
        """
        logging.info("📦 Entered get_bucket method")
        try:
            bucket = self.s3_resource.Bucket(bucket_name)
            logging.info("✅ Bucket acquired")
            return bucket
        except Exception as e:
            raise ForestException(e, sys) from e

    def get_file_object(self, filename: str, bucket_name: str) -> Union[List[object], object]:
        """
        Get the S3 object(s) for a given filename in a specific bucket.

        Args:
            filename (str): File name or prefix.
            bucket_name (str): Name of the S3 bucket.

        Returns:
            Union[List[object], object]: Single or multiple S3 objects.
        """
        logging.info(f"📥 Searching for {filename} in bucket {bucket_name}")
        try:
            bucket = self.get_bucket(bucket_name)

            file_objects = list(bucket.objects.filter(Prefix=filename))

            if not file_objects:
                logging.warning(f"⚠️ No objects found with prefix {filename}")
                raise ForestException(Exception(f"No objects found with prefix {filename}"), sys)

            logging.info(f"✅ Found {len(file_objects)} object(s) with prefix {filename}")
            return file_objects[0] if len(file_objects) == 1 else file_objects

        except Exception as e:
            logging.error(f"❌ Error in get_file_object: {str(e)}")
            raise ForestException(e, sys) from e

    def load_model(self, model_name: str, bucket_name: str, model_dir: str = None) -> object:
        """
        Load a serialized model from S3.

        Args:
            model_name (str): File name of the model.
            bucket_name (str): S3 bucket.
            model_dir (str): Optional folder path in bucket.

        Returns:
            object: Deserialized model object.
        """
        logging.info("📦 Entered load_model method")
        try:
            model_file = f"{model_dir}/{model_name}" if model_dir else model_name
            file_object = self.get_file_object(model_file, bucket_name)
            model_obj = self.read_object(file_object, decode=False)
            model = pickle.loads(model_obj)
            logging.info("✅ Model loaded successfully")
            return model
        except Exception as e:
            raise ForestException(e, sys) from e

    def create_folder(self, folder_name: str, bucket_name: str) -> None:
        """
        Create a folder in S3 (simulated by a key ending with '/').

        Args:
            folder_name (str): Name of the folder to create.
            bucket_name (str): Target S3 bucket.
        """
        logging.info("📁 Entered create_folder method")
        try:
            self.s3_resource.Object(bucket_name, folder_name).load()
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                self.s3_client.put_object(Bucket=bucket_name, Key=folder_name + "/")
                logging.info("✅ Folder created")
            else:
                logging.warning("⚠️ Unexpected ClientError")
        finally:
            logging.info("📁 Exited create_folder method")

    def upload_file(self, from_filename: str, to_filename: str, bucket_name: str, remove: bool = True) -> None:
        """
        Upload a file to S3.

        Args:
            from_filename (str): Local file path.
            to_filename (str): Target path in S3.
            bucket_name (str): Target S3 bucket.
            remove (bool): Whether to delete the local file after upload.
        """
        logging.info(f"📤 Uploading {from_filename} to {bucket_name}/{to_filename}")
        try:
            self.s3_resource.meta.client.upload_file(from_filename, bucket_name, to_filename)

            if remove:
                os.remove(from_filename)
                logging.info(f"🗑️ Removed local file: {from_filename}")
            else:
                logging.info("📁 Local file retained")

            logging.info("✅ Upload completed")

        except Exception as e:
            raise ForestException(e, sys) from e

    def upload_df_as_csv(self, data_frame: DataFrame, local_filename: str, bucket_filename: str, bucket_name: str) -> None:
        """
        Save a DataFrame to CSV and upload to S3.

        Args:
            data_frame (DataFrame): Pandas DataFrame to upload.
            local_filename (str): Temporary local filename.
            bucket_filename (str): S3 target file path.
            bucket_name (str): Target S3 bucket.
        """
        logging.info("📤 Entered upload_df_as_csv")
        try:
            data_frame.to_csv(local_filename, index=False, header=True)
            self.upload_file(local_filename, bucket_filename, bucket_name)
            logging.info("✅ DataFrame uploaded as CSV")
        except Exception as e:
            raise ForestException(e, sys) from e

    def get_df_from_object(self, object_: object) -> DataFrame:
        """
        Convert an S3 object to a pandas DataFrame.

        Args:
            object_ (object): S3 object.

        Returns:
            DataFrame: Loaded DataFrame.
        """
        logging.info("📥 Entered get_df_from_object")
        try:
            content = self.read_object(object_, make_readable=True)
            df = read_csv(content, na_values="na")
            logging.info("✅ DataFrame loaded from object")
            return df
        except Exception as e:
            raise ForestException(e, sys) from e

    def read_csv(self, filename: str, bucket_name: str) -> DataFrame:
        """
        Read a CSV file from S3 and return as DataFrame.

        Args:
            filename (str): S3 file path.
            bucket_name (str): S3 bucket name.

        Returns:
            DataFrame: Loaded DataFrame.
        """
        logging.info("📄 Entered read_csv method")
        try:
            csv_obj = self.get_file_object(filename, bucket_name)
            df = self.get_df_from_object(csv_obj)
            logging.info("✅ CSV read and converted to DataFrame")
            return df
        except Exception as e:
            raise ForestException(e, sys) from e
