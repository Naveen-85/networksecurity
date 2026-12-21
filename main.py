import sys

from networksecurity.components.data_ingestion import DataIngestion
from networksecurity.components.data_validation import DataValidation
from networksecurity.components.data_transformation import DataTransformation
from networksecurity.components.model_trainer import ModelTrainer

from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging

from networksecurity.entity.config_entity import (
    TrainingPipelineConfig,
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    ModelTrainerConfig
)


if __name__ == "__main__":

    try:

        trainingpipelineconfig = TrainingPipelineConfig()


        # ================= DATA INGESTION =================

        dataingestionconfig = DataIngestionConfig(
            trainingpipelineconfig
        )

        data_ingestion = DataIngestion(
            dataingestionconfig
        )

        logging.info("Data Ingestion Started")

        dataingestionartifact = (
            data_ingestion.initiate_data_ingestion()
        )

        logging.info("Data Ingestion Completed")

        print(dataingestionartifact)


        # ================= DATA VALIDATION =================

        data_validation_config = DataValidationConfig(
            trainingpipelineconfig
        )

        data_validation = DataValidation(
            dataingestionartifact,
            data_validation_config
        )

        logging.info("Data Validation Started")

        data_validation_artifact = (
            data_validation.initiate_data_validation()
        )

        logging.info("Data Validation Completed")

        print(data_validation_artifact)


        # ================= DATA TRANSFORMATION =================

        if not data_validation_artifact.validation_status:
            raise ValueError("Data Validation Failed")

        data_transformation_config = DataTransformationConfig(
            trainingpipelineconfig
        )

        data_transformation = DataTransformation(
            data_validation_artifact,
            data_transformation_config
        )

        logging.info("Data Transformation Started")

        data_transformation_artifact = (
            data_transformation.initiate_data_transformation()
        )

        logging.info("Data Transformation Completed")

        print(data_transformation_artifact)


        # ================= MODEL TRAINER =================

        model_trainer_config = ModelTrainerConfig(
            trainingpipelineconfig
        )

        model_trainer = ModelTrainer(
            model_trainer_config=model_trainer_config,
            data_transformation_artifact=data_transformation_artifact
        )

        logging.info("Model Training Started")

        model_trainer_artifact = (
            model_trainer.initiate_model_trainer()
        )

        logging.info("Model Training Completed")

        print(model_trainer_artifact)


    except Exception as e:
        raise NetworkSecurityException(e, sys)