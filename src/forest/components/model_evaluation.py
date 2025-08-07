import sys
import pandas as pd
from sklearn.metrics import f1_score
from dataclasses import dataclass
from typing import Optional

from src.forest.entity.config_entity import ModelEvaluationConfig
from src.forest.entity.artifact_entity import (
    ModelTrainerArtifact, 
    DataIngestionArtifact, 
    ModelEvaluationArtifact
)
from src.forest.utils.main_utils import load_object
from src.forest.exception import ForestException
from src.forest.constant.training_pipeline import TARGET_COLUMN
from src.forest.logger import logging
from src.forest.entity.s3_estimator import SensorEstimator

@dataclass
class EvaluateModelResponse:
    """
    🧾 DataClass to encapsulate evaluation results.
    """
    trained_model_f1_score: float
    best_model_f1_score: Optional[float]
    is_model_accepted: bool
    difference: float


class ModelEvaluation:
    """
    🧪 Orchestrates the model evaluation process.
    """

    def __init__(self, 
                 model_eval_config: ModelEvaluationConfig, 
                 data_ingestion_artifact: DataIngestionArtifact,
                 model_trainer_artifact: ModelTrainerArtifact):
        """
        🏗️ Constructor for ModelEvaluation class.
        """
        try:
            self.model_eval_config = model_eval_config
            self.data_ingestion_artifact = data_ingestion_artifact
            self.model_trainer_artifact = model_trainer_artifact
            logging.info("🔧 ModelEvaluation instance created.")
        except Exception as e:
            raise ForestException(e, sys) from e

    def get_best_model(self) -> Optional[SensorEstimator]:
        """
        📦 Retrieves the best model from S3 (if available).
        """
        try:
            logging.info("🔍 Fetching best model from S3...")
            bucket_name = self.model_eval_config.bucket_name
            model_path = self.model_eval_config.s3_model_key_path

            sensor_estimator = SensorEstimator(bucket_name=bucket_name, model_path=model_path)
            if sensor_estimator.is_model_present(model_path=model_path):
                logging.info("📦 Best model found in S3.")
                return sensor_estimator
            
            logging.info("🚫 No best model found in S3.")
            return None
        except Exception as e:
            raise ForestException(e, sys) from e

    def evaluate_model(self) -> EvaluateModelResponse:
        """
        📊 Compare the newly trained model with the best model (if any).
        Returns evaluation result.
        """
        try:
            logging.info("📥 Reading test data...")
            test_df = pd.read_csv(self.data_ingestion_artifact.test_file_path)
            x, y = test_df.drop(TARGET_COLUMN, axis=1), test_df[TARGET_COLUMN]

            logging.info("🧠 Loading newly trained model...")
            trained_model = load_object(file_path=self.model_trainer_artifact.trained_model_file_path)
            y_hat_trained_model = trained_model.predict(x) # type: ignore

            trained_model_f1_score = float(f1_score(y, y_hat_trained_model, average='micro'))
            logging.info(f"🎯 F1 score of trained model: {trained_model_f1_score}")

            best_model = self.get_best_model()
            best_model_f1_score = None

            if best_model is not None:
                logging.info("🧠 Evaluating best model...")
                y_hat_best_model = best_model.predict(x)
                best_model_f1_score = float(f1_score(y, y_hat_best_model, average='micro'))
                logging.info(f"⭐ F1 score of best model: {best_model_f1_score}")

            tmp_best_score = best_model_f1_score if best_model_f1_score is not None else 0.0
            is_model_accepted = trained_model_f1_score > tmp_best_score
            delta = trained_model_f1_score - tmp_best_score

            result = EvaluateModelResponse(
                trained_model_f1_score=trained_model_f1_score,
                best_model_f1_score=best_model_f1_score,
                is_model_accepted=is_model_accepted,
                difference=delta
            )
            logging.info(f"📋 Evaluation result: {result}")
            return result

        except Exception as e:
            raise ForestException(e, sys) from e

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        """
        🚀 Initiates model evaluation and generates the artifact.
        """
        try:
            logging.info("⚙️ Starting model evaluation pipeline...")
            evaluation_result = self.evaluate_model()

            model_evaluation_artifact = ModelEvaluationArtifact(
                is_model_accepted=evaluation_result.is_model_accepted,
                best_model_path=self.model_trainer_artifact.trained_model_file_path,
                trained_model_path=self.model_trainer_artifact.trained_model_file_path,
                changed_accuracy=evaluation_result.difference
            )
            logging.info(f"📦 ModelEvaluationArtifact created: {model_evaluation_artifact}")
            return model_evaluation_artifact
        except Exception as e:
            raise ForestException(e, sys) from e
