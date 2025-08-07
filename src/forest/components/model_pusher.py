import sys
from src.forest.cloud_storage.aws_storage import SimpleStorageService
from src.forest.exception import ForestException
from src.forest.logger import logging
from src.forest.entity.artifact_entity import ModelPusherArtifact, ModelTrainerArtifact
from src.forest.entity.config_entity import ModelPusherConfig
from src.forest.entity.s3_estimator import SensorEstimator

class ModelPusher:
    """
    🚀 ModelPusher handles the task of pushing a trained ML model to a cloud-based storage system (e.g., AWS S3).
    It acts as the deployment bridge between training and serving.
    """

    def __init__(self, model_trainer_artifact: ModelTrainerArtifact,
                 model_pusher_config: ModelPusherConfig):
        """
        🧠 Initialize the ModelPusher with artifacts from training and configuration for deployment.

        Args:
            model_trainer_artifact (ModelTrainerArtifact): Contains path to the trained model.
            model_pusher_config (ModelPusherConfig): Contains cloud configuration for pushing the model.
        """
        self.s3 = SimpleStorageService()
        self.model_trainer_artifact = model_trainer_artifact
        self.model_pusher_config = model_pusher_config
        self.sensor_estiator = SensorEstimator(
            bucket_name=model_pusher_config.bucket_name,
            model_path=model_pusher_config.s3_model_key_path
        )

    def initiate_model_pusher(self) -> ModelPusherArtifact:
        """
        📤 Push the trained model to the cloud (S3 bucket).

        Returns:
            ModelPusherArtifact: Contains metadata about the push operation (e.g., bucket name, model path).

        Raises:
            ForestException: Custom exception raised if model upload fails.
        """
        logging.info("🧠 Entered `initiate_model_pusher` method of ModelPusher class")
        try:
            logging.info("💾 Saving trained model to S3 bucket...")
            self.sensor_estiator.save_model(
                from_file=self.model_trainer_artifact.trained_model_file_path
            )

            model_pusher_artifact = ModelPusherArtifact(
                bucket_name=self.model_pusher_config.bucket_name,
                s3_model_path=self.model_pusher_config.s3_model_key_path
            )

            logging.info("✅ Model successfully pushed to S3!")
            logging.info(f"📦 ModelPusherArtifact created: {model_pusher_artifact}")
            logging.info("🔚 Exiting `initiate_model_pusher` method of ModelPusher class")

            return model_pusher_artifact

        except Exception as e:
            logging.error("❌ Failed to push model to S3.")
            raise ForestException(e, sys)
