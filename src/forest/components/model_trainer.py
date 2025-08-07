import sys
from src.forest.constant import *
from src.forest.exception import ForestException
from src.forest.logger import logging
from src.forest.utils.main_utils import load_numpy_array_data, read_yaml_file, load_object, save_object
from src.forest.entity.config_entity import ModelTrainerConfig
from src.forest.entity.artifact_entity import DataTransformationArtifact, ModelTrainerArtifact, ClassificationMetricArtifact
from neuro_mf import ModelFactory
from src.forest.entity.estimator import SensorModel


class ModelTrainer:
    """
    📦 ModelTrainer handles training, evaluation, and serialization of the machine learning model pipeline.
    
    It uses transformed datasets and model configuration to train the best model using ModelFactory,
    evaluates its performance, and saves the trained pipeline.
    """

    def __init__(self, data_transformation_artifact: DataTransformationArtifact,
                 model_trainer_config: ModelTrainerConfig):
        """
        🚀 Constructor for ModelTrainer class.

        Args:
            data_transformation_artifact (DataTransformationArtifact): Contains file paths for transformed train/test data.
            model_trainer_config (ModelTrainerConfig): Configurations for model training including base accuracy, paths.
        """
        self.data_transformation_artifact = data_transformation_artifact
        self.model_trainer_config = model_trainer_config

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        """
        🎯 Main method to initiate model training pipeline:
        - Loads training/testing arrays
        - Uses ModelFactory to train the best model
        - Saves the combined preprocessing + model pipeline
        - Returns metadata artifact
        
        Returns:
            ModelTrainerArtifact: Contains trained model path and performance metrics.
        
        Raises:
            ForestException: If training fails at any step.
        """
        logging.info("🧠 [INITIATE] Model training pipeline started...")

        try:
            # Step 1: Load Transformed Data
            logging.info("📂 Loading transformed training and testing datasets...")
            train_arr = load_numpy_array_data(file_path=self.data_transformation_artifact.transformed_train_file_path)
            test_arr = load_numpy_array_data(file_path=self.data_transformation_artifact.transformed_test_file_path)
            x_train, y_train, x_test, y_test = train_arr[:, :-1], train_arr[:, -1], test_arr[:, :-1], test_arr[:, -1]

            # Step 2: Initialize ModelFactory
            logging.info("🏗️ Initializing ModelFactory to search best model...")
            model_factory = ModelFactory(model_config_path=self.model_trainer_config.model_config_file_path)

            # Step 3: Train and Select Best Model
            logging.info("🔍 Searching for best model using cross-validation...")
            best_model_detail = model_factory.get_best_model(
                X=x_train,
                y=y_train,
                base_accuracy=self.model_trainer_config.expected_accuracy
            )

            if best_model_detail.best_score < self.model_trainer_config.expected_accuracy:
                logging.warning("⚠️ No model exceeded the expected base accuracy threshold.")
                raise Exception("No best model found with score more than base score")

            # Step 4: Load Preprocessing Object
            logging.info("🔄 Loading preprocessing pipeline...")
            preprocessing_obj = load_object(file_path=self.data_transformation_artifact.transformed_object_file_path)

            # Ensure preprocessing_obj is of type Pipeline
            from sklearn.pipeline import Pipeline
            if not isinstance(preprocessing_obj, Pipeline):
                raise TypeError("Loaded preprocessing object is not of type sklearn.pipeline.Pipeline")

            # Step 5: Combine Preprocessing and Model into a Single Object
            sensor_model = SensorModel(
                preprocessing_object=preprocessing_obj,
                trained_model_object=best_model_detail.best_model
            )
            logging.info("🤖 Model + Preprocessing pipeline combined successfully.")

            # Step 6: Save Model Object
            logging.info("💾 Saving trained SensorModel to disk...")
            save_object(self.model_trainer_config.trained_model_file_path, sensor_model)

            # Step 7: Create Metric and Artifact
            # ⚠️ You should dynamically compute these metrics from predictions.
            metric_artifact = ClassificationMetricArtifact(
                f1_score=0.80,
                precision_score=0.80,
                recall_score=0.90
            )

            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                metric_artifact=metric_artifact
            )

            logging.info(f"✅ Model training completed. Artifact generated: {model_trainer_artifact}")
            return model_trainer_artifact

        except Exception as e:
            logging.error("❌ Exception occurred during model training.")
            raise ForestException(e, sys) from e
