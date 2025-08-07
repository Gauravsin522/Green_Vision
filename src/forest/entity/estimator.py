import sys
from pandas import DataFrame
from sklearn.pipeline import Pipeline
from typing import Any
from dataclasses import dataclass
from src.forest.exception import ForestException
from src.forest.logger import logging

class TargetValueMapping:
    """
    Encodes target labels into numerical format and provides reverse mapping.

    Attributes:
        neg (int): Mapping for negative class (0)
        pos (int): Mapping for positive class (1)
    """

    def __init__(self):
        self.neg: int = 0
        self.pos: int = 1

    def _asdict(self) -> dict:
        """
        Returns the mapping as a dictionary.

        Returns:
            dict: Dictionary of label-value mappings.
        """
        return self.__dict__

    def reverse_mapping(self) -> dict:
        """
        Returns a reverse dictionary with values as keys and keys as values.

        Returns:
            dict: Reverse mapping of label-value pairs.
        """
        mapping_response = self._asdict()
        return dict(zip(mapping_response.values(), mapping_response.keys()))


class SensorModel:
    """
    Wrapper class that holds the preprocessing pipeline and trained ML model for predictions.

    Attributes:
        preprocessing_object (Pipeline): Sklearn pipeline used for transforming input features.
        trained_model_object (object): Trained machine learning model.
    """
    def __init__(self, preprocessing_object: Pipeline, trained_model_object: Any):
        """
        Initializes the SensorModel with preprocessing and model objects.

        Args:
            preprocessing_object (Pipeline): The feature transformation pipeline.
            trained_model_object (Any): The trained model object.
        """
        self.preprocessing_object = preprocessing_object
        self.trained_model_object = trained_model_object
        self.trained_model_object = trained_model_object

    def predict(self, dataframe: DataFrame) -> DataFrame:
        """
        Transforms the input DataFrame and makes predictions.

        Args:
            dataframe (DataFrame): Input data to predict on.

        Returns:
            DataFrame: Model predictions.

        Raises:
            ForestException: If any error occurs during prediction.
        """
        logging.info("📥 Entered `predict()` method of SensorModel class.")

        try:
            logging.info("🔄 Transforming input data using preprocessing pipeline...")
            transformed_feature = self.preprocessing_object.transform(dataframe)

            logging.info("🧠 Making predictions using the trained model...")
            predictions = self.trained_model_object.predict(transformed_feature)

            logging.info("✅ Prediction completed successfully.")
            return predictions

        except Exception as e:
            logging.error("❌ Error during prediction process.")
            raise ForestException(e, sys) from e

    def __repr__(self):
        """
        Returns a string representation of the model class.

        Returns:
            str: Model class name.
        """
        return f"{type(self.trained_model_object).__name__}()"

    def __str__(self):
        """
        Returns a string version of the model class name.

        Returns:
            str: Model class name.
        """
        return f"{type(self.trained_model_object).__name__}()"
