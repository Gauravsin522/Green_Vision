import sys
import numpy as np
import pandas as pd
from pandas import DataFrame
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

from src.forest.exception import ForestException
from src.forest.logger import logging
from src.forest.utils.main_utils import save_object, save_numpy_array_data, read_yaml_file
from src.forest.constant.training_pipeline import TARGET_COLUMN, SCHEMA_FILE_PATH
from src.forest.entity.config_entity import DataTransformationConfig
from src.forest.entity.artifact_entity import DataIngestionArtifact, DataTransformationArtifact


class DataTransformation:
    """
    Handles the transformation of raw training and testing data into a format
    suitable for machine learning model training.

    Attributes:
        data_ingestion_artifact (DataIngestionArtifact): Artifact containing paths to ingested train/test files.
        data_transformation_config (DataTransformationConfig): Configurations for transformation (save paths, etc).
    """

    def __init__(self, data_ingestion_artifact: DataIngestionArtifact,
                 data_transformation_config: DataTransformationConfig):
        """
        Initializes DataTransformation with the necessary artifacts and configuration.

        Args:
            data_ingestion_artifact (DataIngestionArtifact): Paths to training and testing data.
            data_transformation_config (DataTransformationConfig): File paths and settings for saving outputs.
        """
        self.data_ingestion_artifact = data_ingestion_artifact
        self.data_transformation_config = data_transformation_config

    @staticmethod
    def read_data(file_path: str) -> pd.DataFrame:
        """
        Reads a CSV file from the given path.

        Args:
            file_path (str): Path to the CSV file.

        Returns:
            pd.DataFrame: Loaded dataset.
        """
        try:
            logging.info(f"📥 Reading data from file: {file_path}")
            return pd.read_csv(file_path)
        except Exception as e:
            raise ForestException(e, sys)

    def get_data_transformer_object(self) -> ColumnTransformer:
        """
        Creates and returns a preprocessing pipeline for numerical features.

        Returns:
            sklearn.compose.ColumnTransformer: Preprocessor object.
        """
        logging.info("🔧 [START] get_data_transformer_object method initiated ⚙️")
        
        try:
            logging.info("📑 Reading schema config from YAML")
            _schema_config = read_yaml_file(file_path=SCHEMA_FILE_PATH)

            num_features = _schema_config['numerical_columns']
            categorical_feature = _schema_config["categorical_columns"]

            logging.info(f"🔢 Numerical Columns: {num_features}")
            logging.info(f"🔤 Categorical Columns (currently unused): {categorical_feature}")

            numerical_pipeline = Pipeline(steps=[
                ('🧼 Imputer', SimpleImputer(strategy='median')),
                ('📊 Scaler', StandardScaler())
            ])

            preprocessor = ColumnTransformer([
                ("🔄 Numerical_Pipeline", numerical_pipeline, num_features)
            ])

            logging.info("✅ Preprocessor object created successfully 🧠")
            logging.info("🔧 [END] get_data_transformer_object method completed ✔️")

            return preprocessor

        except Exception as e:
            raise ForestException(e, sys) from e

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        """
        Applies preprocessing to train and test datasets, saves transformed data and preprocessing object.

        Returns:
            DataTransformationArtifact: Paths to the transformed data and saved preprocessor.
        """
        logging.info("🚀 [START] Data Transformation process initiated 🔁")

        try:
            preprocessor = self.get_data_transformer_object()
            logging.info("🧠 Preprocessor object acquired")

            train_df = DataTransformation.read_data(file_path=self.data_ingestion_artifact.trained_file_path)
            test_df = DataTransformation.read_data(file_path=self.data_ingestion_artifact.test_file_path)

            logging.info("📂 Training and Testing datasets loaded")

            input_feature_train_df = train_df.drop(columns=[TARGET_COLUMN], axis=1)
            target_feature_train_df = train_df[TARGET_COLUMN]

            input_feature_test_df = test_df.drop(columns=[TARGET_COLUMN], axis=1)
            target_feature_test_df = test_df[TARGET_COLUMN]

            logging.info("🧪 Splitting into input features and target column completed")

            logging.info("⚙️ Applying preprocessor to training and testing input features")
            input_feature_train_arr = preprocessor.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessor.transform(input_feature_test_df)

            logging.info("✅ Transformation complete for both train and test sets")

            train_arr = np.c_[input_feature_train_arr, np.array(target_feature_train_df)]
            test_arr = np.c_[input_feature_test_arr, np.array(target_feature_test_df)]

            logging.info("🔗 Concatenated features and targets")

            save_object(self.data_transformation_config.transformed_object_file_path, preprocessor)
            save_numpy_array_data(self.data_transformation_config.transformed_train_file_path, array=train_arr)
            save_numpy_array_data(self.data_transformation_config.transformed_test_file_path, array=test_arr)

            logging.info("💾 Saved all transformed data and preprocessor object")

            data_transformation_artifact = DataTransformationArtifact(
                transformed_object_file_path=self.data_transformation_config.transformed_object_file_path,
                transformed_train_file_path=self.data_transformation_config.transformed_train_file_path,
                transformed_test_file_path=self.data_transformation_config.transformed_test_file_path
            )

            logging.info("🎯 DataTransformationArtifact created successfully")
            logging.info("🏁 [END] Data Transformation process completed ✅")
            return data_transformation_artifact

        except Exception as e:
            raise ForestException(e, sys) from e
