import sys
from pandas import DataFrame
from typing import Optional

from src.forest.cloud_storage.aws_storage import SimpleStorageService
from src.forest.entity.estimator import SensorModel
from src.forest.exception import ForestException


class SensorEstimator:
    """
    Handles model storage and prediction using AWS S3.
    """

    def __init__(self, bucket_name, model_path):
        """
        Initialize SensorEstimator with bucket and model path.
        :param bucket_name: S3 bucket where model is stored
        :param model_path: S3 key path to the model file
        """
        self.bucket_name = bucket_name
        self.model_path = model_path
        self.s3 = SimpleStorageService()
        self.loaded_model: Optional[SensorModel] = None

    def is_model_present(self, model_path):
        """
        Check if the model file exists in the S3 bucket.
        :param model_path: Optional path override (defaults to self.model_path)
        :return: True if model exists, False otherwise
        """
        try:
            return self.s3.s3_key_path_available(bucket_name=self.bucket_name, s3_key=model_path)
        except ForestException as e:
            print(e)
            return False

    def load_model(self) -> SensorModel:
        """
        Load model from S3.
        :return: SensorModel instance
        """
        return self.s3.load_model(self.model_path, bucket_name=self.bucket_name)  # type: ignore

    def save_model(self, from_file: str, remove: bool = False) -> None:
        """
        Upload model to S3.
        :param from_file: Local file path of the model
        :param remove: Whether to delete the local file after upload
        """
        try:
            self.s3.upload_file(
                from_filename=from_file,
                to_filename=self.model_path,
                bucket_name=self.bucket_name,
                remove=remove
            )
        except Exception as e:
            raise ForestException(e, sys)

    def predict(self, dataframe: DataFrame):
        """
        Perform prediction using the loaded model.
        :param dataframe: Input features as pandas DataFrame
        :return: Predictions
        """
        try:
            if self.loaded_model is None:
                self.loaded_model = self.load_model()

            return self.loaded_model.predict(dataframe=dataframe)
        except Exception as e:
            raise ForestException(e, sys)
