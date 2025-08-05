from src.forest.configuration.mongo_db_connection import MangoDBClient
from src.forest.constant.database import DATABASE_NAME
from src.forest.exception import ForestException
from src.forest.logger import logging
import pandas as pd
import sys
from typing import Optional
import numpy as np

class ForestData:
    """
    A utility class to interact with MongoDB collections and export them as pandas DataFrames.

    Attributes:
        mongo_client (MangoDBClient): An instance of the MongoDB client for database operations.
    """

    def __init__(self) -> None:
        """
        Initializes the ForestData instance by creating a MongoDB client connection.

        Raises:
            ForestException: If the MongoDB client fails to initialize.
        """
        try:
            self.mongo_client = MangoDBClient(database_name=DATABASE_NAME)
        except Exception as e:
            raise ForestException(e, sys)

    def export_collection_as_dataframe(self, collection_name: str, database_name: Optional[str] = None) -> pd.DataFrame:
        """
        Exports a MongoDB collection as a pandas DataFrame.

        Args:
            collection_name (str): The name of the MongoDB collection to export.
            database_name (Optional[str]): Optional name of the database. Defaults to the initialized database.

        Returns:
            pd.DataFrame: A DataFrame containing the collection data.

        Raises:
            ForestException: If any error occurs during data retrieval or transformation.
        """
        try:
            # Select the appropriate collection
            if database_name is None:
                collection = self.mongo_client.database[collection_name]
            else:
                collection = self.mongo_client[database_name][collection_name]  # type: ignore

            # Convert collection documents to DataFrame
            df = pd.DataFrame(list(collection.find()))

            # Drop MongoDB's default '_id' column if present
            if "_id" in df.columns:
                df = df.drop(columns=["_id"])

            # Replace string 'na' with actual NaN values
            df.replace({'na': np.nan}, inplace=True)

            return df

        except Exception as e:
            raise ForestException(e, sys)
