import sys
import os
import numpy as np
import pandas as pd

from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline

from networksecurity.constants.training_pipeline import (
    TARGET_COLUMN,
    DATA_TRANSFORMATION_IMPUTER_PARAMS
)

from networksecurity.entity.artifact_entity import (
    DataTransformationArtifact,
    DataValidationArtifact
)

from networksecurity.entity.config_entity import DataTransformationConfig

from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging

from networksecurity.utils.main_utils.utils import (
    save_numpy_array_data,
    save_object
)


class DataTransformation:

    def __init__(
        self,
        data_validation_artifact: DataValidationArtifact,
        data_transformation_config: DataTransformationConfig
    ):
        try:
            self.data_validation_artifact = data_validation_artifact
            self.data_transformation_config = data_transformation_config

        except Exception as e:
            raise NetworkSecurityException(e, sys)


    @staticmethod
    def read_data(file_path) -> pd.DataFrame:

        try:
            return pd.read_csv(file_path)

        except Exception as e:
            raise NetworkSecurityException(e, sys)


    def get_data_transformer_object(self) -> Pipeline:

        try:
            logging.info("Initializing data transformer")

            imputer = KNNImputer(
                **DATA_TRANSFORMATION_IMPUTER_PARAMS
            )

            logging.info(
                f"KNNImputer parameters: {DATA_TRANSFORMATION_IMPUTER_PARAMS}"
            )

            processor = Pipeline([
                ("imputer", imputer)
            ])

            return processor

        except Exception as e:
            raise NetworkSecurityException(e, sys)


    def initiate_data_transformation(self) -> DataTransformationArtifact:

        try:
            logging.info("Starting data transformation")

            if not self.data_validation_artifact.validation_status:
                raise ValueError("Data validation failed")

            # Step 1: Read validated train and test datasets

            train_df = DataTransformation.read_data(
                self.data_validation_artifact.valid_train_file_path
            )

            test_df = DataTransformation.read_data(
                self.data_validation_artifact.valid_test_file_path
            )


            # Step 2: Separate training features and target

            input_feature_train_df = train_df.drop(
                columns=[TARGET_COLUMN]
            )

            target_feature_train_df = train_df[TARGET_COLUMN]

            target_feature_train_df = target_feature_train_df.replace(-1, 0)


            # Step 3: Separate testing features and target

            input_feature_test_df = test_df.drop(
                columns=[TARGET_COLUMN]
            )

            target_feature_test_df = test_df[TARGET_COLUMN]

            target_feature_test_df = target_feature_test_df.replace(-1, 0)


            # Step 4: Initialize preprocessing pipeline

            preprocessor = self.get_data_transformer_object()


            # Step 5: Fit preprocessor on training data

            preprocessor_object = preprocessor.fit(
                input_feature_train_df
            )


            # Step 6: Transform training and testing features

            transformed_input_train_feature = (
                preprocessor_object.transform(
                    input_feature_train_df
                )
            )

            transformed_input_test_feature = (
                preprocessor_object.transform(
                    input_feature_test_df
                )
            )


            # Step 7: Combine transformed features and target

            train_arr = np.c_[
                transformed_input_train_feature,
                np.array(target_feature_train_df)
            ]

            test_arr = np.c_[
                transformed_input_test_feature,
                np.array(target_feature_test_df)
            ]


            # Step 8: Save transformed NumPy arrays

            save_numpy_array_data(
                file_path=self.data_transformation_config.transformed_train_file_path,
                array=train_arr
            )

            save_numpy_array_data(
                file_path=self.data_transformation_config.transformed_test_file_path,
                array=test_arr
            )


            # Step 9: Save fitted preprocessing object

            save_object(
                file_path=self.data_transformation_config.transformed_object_file_path,
                obj=preprocessor_object
            )

            save_object(
                file_path=os.path.join("final_model", "preprocessor.pkl"),
                obj=preprocessor_object
            )


            # Step 10: Create data transformation artifact

            data_transformation_artifact = DataTransformationArtifact(

                transformed_object_file_path=(
                    self.data_transformation_config.transformed_object_file_path
                ),

                transformed_train_file_path=(
                    self.data_transformation_config.transformed_train_file_path
                ),

                transformed_test_file_path=(
                    self.data_transformation_config.transformed_test_file_path
                )
            )

            logging.info("Data transformation completed successfully")

            return data_transformation_artifact

        except Exception as e:
            raise NetworkSecurityException(e, sys)