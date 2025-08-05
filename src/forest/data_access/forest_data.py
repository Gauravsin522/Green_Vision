from src.forest.configuration.mongo_db_connection import MongoDBClient
from src.forest.constant.database import DATABASE_NAME
from src.forest.exception import ForestException
from src.forest.logger import logging
import pandas as pd
import sys
from typing import Optional
import numpy as np

class ForestData:
    """
    🎯 Utility class to interact with MongoDB and export collections as pandas DataFrames.

    Attributes:
        mongo_client (MangoDBClient): Connected MongoDB client for accessing collections.
    """

    def __init__(self) -> None:
        """
        🔧 Initializes a connection to MongoDB using MangoDBClient.

        Raises:
            ForestException: Raised if database initialization fails.
        """
        try:
            self.mongo_client = MongoDBClient(database_name=DATABASE_NAME)
            logging.info("🟢 MongoDB client initialized successfully.")
        except Exception as e:
            logging.error("❌ Failed to initialize MongoDB client.")
            raise ForestException(e, sys)

    def export_collection_as_dataframe(self, collection_name: str, database_name: Optional[str] = None) -> pd.DataFrame:
        """
        📤 Exports a MongoDB collection as a pandas DataFrame.

        Args:
            collection_name (str): Name of the collection to export.
            database_name (Optional[str]): Target database (defaults to predefined database).

        Returns:
            pd.DataFrame: DataFrame containing cleaned and structured collection data.

        Raises:
            ForestException: If data fetching or transformation fails.
        """
        try:
            logging.info(f"📡 Attempting to fetch collection: '{collection_name}'")

            # Use default database if not specified
            if database_name is None:
                collection = self.mongo_client.database[collection_name]
            else:
                collection = self.mongo_client[database_name][collection_name]  # type: ignore

            # Retrieve all documents and convert to DataFrame
            df = pd.DataFrame(list(collection.find()))
            logging.info(f"📄 Collection '{collection_name}' fetched with {df.shape[0]} records.")

            # Drop MongoDB’s default '_id' field if present
            if "_id" in df.columns:
                df.drop(columns=["_id"], inplace=True)
                logging.debug("🗑️ Dropped '_id' column from DataFrame.")

            # Replace string 'na' with np.nan
            df.replace({'na': np.nan}, inplace=True)
            logging.debug("🔄 Replaced string 'na' with np.nan.")

            logging.info(f"✅ Data export successful: {df.shape[0]} rows × {df.shape[1]} columns.")
            return df

        except Exception as e:
            logging.error("🔥 Exception occurred during collection export.")
            raise ForestException(e, sys)
