import sys, os
import shutil
import pandas as pd
from zipfile import ZipFile
from pandas import DataFrame
from sklearn.model_selection import train_test_split

from src.forest.entity.config_entity import DataIngestionConfig
from src.forest.entity.artifact_entity import DataIngestionArtifact
from src.forest.exception import ForestException
from src.forest.logger import logging
from src.forest.utils.main_utils import read_yaml_file, create_directories
from src.forest.constant.training_pipeline import SCHEMA_FILE_PATH
from src.forest.data_access.forest_data import ForestData


class DataIngestion:
    """
    🔁 DataIngestion Pipeline Component
    
    Responsible for:
    - Fetching data from MongoDB
    - Saving it to a local feature store
    - Splitting into train/test sets
    - Returning file paths as artifacts
    """

    def __init__(self, data_ingestion_config: DataIngestionConfig = DataIngestionConfig()):
        """
        Initializes DataIngestion with configuration for paths and parameters.
        """
        try:
            self.data_ingestion_config = data_ingestion_config
        except Exception as e:
            raise ForestException(e, sys)

    def export_data_into_feature_store(self) -> DataFrame:
        """
        📦 Export data from MongoDB to a local CSV feature store.

        Returns:
            pd.DataFrame: The exported raw dataset.
        """
        try:
            logging.info("📥 Exporting data from MongoDB...")
            sensor_data = ForestData()

            # Fetching dataframe from MongoDB
            dataframe = sensor_data.export_collection_as_dataframe(
                collection_name=self.data_ingestion_config.collection_name
            )

            logging.info(f"📊 DataFrame shape: {dataframe.shape}")

            # Saving to feature store path
            feature_store_file_path = self.data_ingestion_config.feature_store_file_path
            dir_path = os.path.dirname(feature_store_file_path)
            os.makedirs(dir_path, exist_ok=True)

            logging.info(f"💾 Saving to feature store: {feature_store_file_path}")
            dataframe.to_csv(feature_store_file_path, index=False, header=True)
            return dataframe

        except Exception as e:
            raise ForestException(e, sys)

    def split_data_as_train_test(self, dataframe: DataFrame) -> None:
        """
        ✂️ Split data into train and test sets and save to configured paths.

        Args:
            dataframe (pd.DataFrame): The full input dataset.
        """
        logging.info("🔀 Splitting data into train/test sets...")
        try:
            train_set, test_set = train_test_split(
                dataframe,
                test_size=self.data_ingestion_config.train_test_split_ratio
            )
            logging.info("✅ Train/test split completed")

            # Creating output directory if it doesn’t exist
            dir_path = os.path.dirname(self.data_ingestion_config.training_file_path)
            os.makedirs(dir_path, exist_ok=True)

            logging.info("📤 Saving train and test datasets to disk...")
            train_set.to_csv(self.data_ingestion_config.training_file_path, index=False, header=True)
            test_set.to_csv(self.data_ingestion_config.testing_file_path, index=False, header=True)
            logging.info("✅ Exported train and test datasets successfully")

        except Exception as e:
            raise ForestException(e, sys) from e

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        """
        🚀 Complete pipeline to:
        1. Export data from DB
        2. Drop columns (from schema)
        3. Split & save train/test files
        4. Return data ingestion artifact
        
        Returns:
            DataIngestionArtifact: Contains file paths of train and test sets.
        """
        logging.info("🛠️ Starting full data ingestion process...")

        try:
            # Step 1: Export raw data
            dataframe = self.export_data_into_feature_store()

            # Step 2: Drop unused columns
            _schema_config = read_yaml_file(file_path=SCHEMA_FILE_PATH)
            dataframe = dataframe.drop(_schema_config["drop_columns"], axis=1)
            logging.info("🧹 Dropped unnecessary columns")

            # Step 3: Train/test split
            self.split_data_as_train_test(dataframe)

            # Step 4: Prepare artifact
            data_ingestion_artifact = DataIngestionArtifact(
                trained_file_path=self.data_ingestion_config.training_file_path,
                test_file_path=self.data_ingestion_config.testing_file_path
            )
            logging.info(f"📦 Created data ingestion artifact: {data_ingestion_artifact}")
            logging.info("✅ Data ingestion process completed successfully")
            return data_ingestion_artifact

        except Exception as e:
            raise ForestException(e, sys) from e
