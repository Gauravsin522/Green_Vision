import sys
import os
import pandas as pd
from pandas import DataFrame
from src.forest.exception import ForestException
from src.forest.logger import logging
from src.forest.utils.main_utils import read_yaml_file
from src.forest.constant.training_pipeline import SCHEMA_FILE_PATH
from src.forest.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from src.forest.entity.config_entity import DataValidationConfig

class DataValidation:
    """
    Class Name :   DataValidation
    Description :  Validates the dataset based on schema (column count, data types, missing numerical columns)
    """

    def __init__(self, data_ingestion_artifact: DataIngestionArtifact, data_validation_config: DataValidationConfig):
        """
        Constructor for DataValidation
        """
        self.data_ingestion_artifact = data_ingestion_artifact
        self.data_validation_config = data_validation_config
        self._schema_config = read_yaml_file(file_path=SCHEMA_FILE_PATH)

    def validate_number_of_columns(self, dataframe: DataFrame) -> bool:
        """
        Check if the dataframe has the same number of columns as defined in schema.
        """
        try:
            status = len(dataframe.columns) == len(self._schema_config['columns'])
            logging.info(f"🔢 Column count validation: {'✅ Passed' if status else '❌ Failed'}")
            return status
        except Exception as e:
            raise ForestException(e, sys)

    @staticmethod
    def read_data(file_path: str) -> DataFrame:
        """
        Read CSV file from given path
        """
        try:
            logging.info(f"📄 Reading data from: {file_path}")
            return pd.read_csv(file_path)
        except Exception as e:
            raise ForestException(e, sys)

    def is_numerical_column_exist(self, df: DataFrame) -> bool:
        """
        Check if all required numerical columns are present in dataframe.
        """
        try:
            dataframe_columns = df.columns
            missing_numerical_columns = [col for col in self._schema_config['numerical_columns'] if col not in dataframe_columns]
            status = len(missing_numerical_columns) == 0
            logging.info(f"📊 Numerical column check: {'✅ All present' if status else '⚠️ Missing'} -> {missing_numerical_columns}")
            return status
        except Exception as e:
            raise ForestException(e, sys)

    def initiate_data_validation(self) -> DataValidationArtifact:
        """
        📌 Method: initiate_data_validation  
        📝 Description: Orchestrates column & numerical validation. Generates DataValidationArtifact.
        🔁 Output: DataValidationArtifact object
        ❌ On Failure: Raises ForestException
        """
        logging.info("🚀 Starting Data Validation Phase")
        try:
            validation_error_msg = ""

            # Load train and test datasets
            train_df = self.read_data(file_path=self.data_ingestion_artifact.trained_file_path)
            test_df = self.read_data(file_path=self.data_ingestion_artifact.test_file_path)

            # Validate columns
            if not self.validate_number_of_columns(dataframe=train_df):
                validation_error_msg += "❌ Missing columns in training data.\n"

            if not self.validate_number_of_columns(dataframe=test_df):
                validation_error_msg += "❌ Missing columns in test data.\n"

            # Validate numerical columns
            if not self.is_numerical_column_exist(df=train_df):
                validation_error_msg += "⚠️ Missing numerical columns in training data.\n"

            if not self.is_numerical_column_exist(df=test_df):
                validation_error_msg += "⚠️ Missing numerical columns in test data.\n"

            # Determine final status
            validation_status = len(validation_error_msg) == 0
            if validation_status:
                logging.info("🎯 Data Validation ✅ PASSED")
            else:
                logging.warning(f"🧨 Data Validation ❌ FAILED:\n{validation_error_msg.strip()}")

            # Create artifact
            data_validation_artifact = DataValidationArtifact(
                validation_status=validation_status,
                valid_train_file_path=self.data_ingestion_artifact.trained_file_path,
                valid_test_file_path=self.data_ingestion_artifact.test_file_path,
                invalid_train_file_path=self.data_validation_config.invalid_train_file_path,
                invalid_test_file_path=self.data_validation_config.invalid_test_file_path,
                drift_report_file_path=self.data_validation_config.drift_report_file_path
            )

            logging.info(f"📦 DataValidationArtifact created: {data_validation_artifact}")
            return data_validation_artifact

        except Exception as e:
            raise ForestException(e, sys)
