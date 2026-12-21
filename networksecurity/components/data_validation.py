import os
import sys
import pandas as pd

from scipy.stats import ks_2samp

from networksecurity.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact
)

from networksecurity.entity.config_entity import DataValidationConfig
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging

from networksecurity.constants.training_pipeline import SCHEMA_FILE_PATH

from networksecurity.utils.main_utils.utils import (
    read_yaml_file,
    write_yaml_file
)


class DataValidation:

    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig
    ):

        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config = data_validation_config

            self._schema_config = read_yaml_file(SCHEMA_FILE_PATH)

        except Exception as e:
            raise NetworkSecurityException(e, sys)


    @staticmethod
    def read_data(file_path) -> pd.DataFrame:

        try:
            return pd.read_csv(file_path)

        except Exception as e:
            raise NetworkSecurityException(e, sys)


    def validate_number_of_columns(
        self,
        dataframe: pd.DataFrame
    ) -> bool:

        try:

            number_of_columns = len(
                self._schema_config["columns"]
            )

            logging.info(
                f"Required number of columns: {number_of_columns}"
            )

            logging.info(
                f"DataFrame has columns: {len(dataframe.columns)}"
            )

            return len(dataframe.columns) == number_of_columns

        except Exception as e:
            raise NetworkSecurityException(e, sys)


    def detect_dataset_drift(
        self,
        base_df,
        current_df,
        threshold=0.05
    ) -> bool:

        try:

            status = True
            report = {}

            for column in base_df.columns:

                d1 = base_df[column].dropna()
                d2 = current_df[column].dropna()

                if d1.empty or d2.empty:

                    report[column] = {
                        "p_value": None,
                        "drift_status": None,
                        "reason": "Insufficient non-missing data"
                    }

                    status = False
                    continue

                is_same_dist = ks_2samp(d1, d2)

                if threshold <= is_same_dist.pvalue:
                    is_found = False

                else:
                    is_found = True
                    status = False

                report.update({
                    column: {
                        "p_value": float(is_same_dist.pvalue),
                        "drift_status": is_found
                    }
                })

            drift_report_file_path = (
                self.data_validation_config.drift_report_file_path
            )

            dir_path = os.path.dirname(drift_report_file_path)

            os.makedirs(dir_path, exist_ok=True)

            write_yaml_file(
                file_path=drift_report_file_path,
                content=report
            )

            return status

        except Exception as e:
            raise NetworkSecurityException(e, sys)


    def initiate_data_validation(self) -> DataValidationArtifact:

        try:

            train_file_path = (
                self.data_ingestion_artifact.trained_file_path
            )

            test_file_path = (
                self.data_ingestion_artifact.test_file_path
            )

            # Read training and testing datasets

            train_dataframe = DataValidation.read_data(
                train_file_path
            )

            test_dataframe = DataValidation.read_data(
                test_file_path
            )

            # Validate number of columns

            train_status = self.validate_number_of_columns(
                dataframe=train_dataframe
            )

            test_status = self.validate_number_of_columns(
                dataframe=test_dataframe
            )

            # Validate column names

            expected_columns = {
                column
                for item in self._schema_config["columns"]
                for column in item
            }

            train_status = (
                train_status
                and set(train_dataframe.columns) == expected_columns
            )

            test_status = (
                test_status
                and set(test_dataframe.columns) == expected_columns
            )

            status = train_status and test_status

            # Check dataset drift only if schema validation passes

            if status:

                status = self.detect_dataset_drift(
                    base_df=train_dataframe,
                    current_df=test_dataframe
                )

            else:

                logging.error("Schema validation failed")

                write_yaml_file(
                    file_path=self.data_validation_config.drift_report_file_path,
                    content={
                        "schema_validation": False,
                        "train_status": train_status,
                        "test_status": test_status,
                        "drift_check": "Not performed"
                    }
                )

            # Save validated datasets

            if status:

                dir_path = os.path.dirname(
                    self.data_validation_config.valid_train_file_path
                )

                os.makedirs(dir_path, exist_ok=True)

                train_dataframe.to_csv(
                    self.data_validation_config.valid_train_file_path,
                    index=False,
                    header=True
                )

                test_dataframe.to_csv(
                    self.data_validation_config.valid_test_file_path,
                    index=False,
                    header=True
                )

            else:

                # Save invalid datasets

                dir_path = os.path.dirname(
                    self.data_validation_config.invalid_train_file_path
                )

                os.makedirs(dir_path, exist_ok=True)

                train_dataframe.to_csv(
                    self.data_validation_config.invalid_train_file_path,
                    index=False,
                    header=True
                )

                test_dataframe.to_csv(
                    self.data_validation_config.invalid_test_file_path,
                    index=False,
                    header=True
                )

            # Create Data Validation Artifact

            data_validation_artifact = DataValidationArtifact(

                validation_status=status,

                valid_train_file_path=(
                    self.data_validation_config.valid_train_file_path
                    if status else None
                ),

                valid_test_file_path=(
                    self.data_validation_config.valid_test_file_path
                    if status else None
                ),

                invalid_train_file_path=(
                    self.data_validation_config.invalid_train_file_path
                    if not status else None
                ),

                invalid_test_file_path=(
                    self.data_validation_config.invalid_test_file_path
                    if not status else None
                ),

                drift_report_file_path=(
                    self.data_validation_config.drift_report_file_path
                )
            )

            return data_validation_artifact

        except Exception as e:
            raise NetworkSecurityException(e, sys)