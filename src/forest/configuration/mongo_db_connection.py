import sys
import os
import pymongo  # type: ignore
import certifi
from dotenv import load_dotenv
from src.forest.exception import ForestException
from src.forest.constant.database import DATABASE_NAME

# Load environment variables from .env file
load_dotenv()

# Get the path to the CA certificate for TLS/SSL verification
ca = certifi.where()

class MangoDBClient:
    """
    A MongoDB client wrapper for connecting to a MongoDB Atlas cluster.

    Attributes:
        client (MongoClient): A shared MongoClient instance across all objects.
        database (Database): The MongoDB database instance.
        database_name (str): Name of the database to connect to.
    """
    client = None

    def __init__(self, database_name: str = DATABASE_NAME) -> None:
        """
        Initializes the MangoDBClient instance by establishing a connection to the MongoDB cluster.

        Args:
            database_name (str): The name of the database to connect to. Defaults to DATABASE_NAME.

        Raises:
            ForestException: If any error occurs during the connection setup.
        """
        try:
            # Initialize the MongoDB client only once (singleton pattern)
            if MangoDBClient.client is None:
                mongo_db_url = os.getenv("MONGO_DB_URL")

                
                if mongo_db_url is None:
                    raise Exception('MongoDB connection URL is not set.')

                # Create a new MongoClient with TLS/SSL certificate verification
                MangoDBClient.client = pymongo.MongoClient(mongo_db_url, tlsCAFile=ca)

            # Assign the shared client and connect to the specified database
            self.client = MangoDBClient.client
            self.database = self.client[database_name]
            self.database_name = database_name

        except Exception as e:
            # Wrap and raise any exception as a custom ForestException
            raise ForestException(e, sys)
