import os
import sys

import mlflow
import mlflow.sklearn

from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging

from networksecurity.entity.artifact_entity import (
    DataTransformationArtifact,
    ModelTrainerArtifact
)

from networksecurity.entity.config_entity import ModelTrainerConfig

from networksecurity.utils.ml_utils.model.estimator import NetworkModel

from networksecurity.utils.main_utils.utils import (
    save_object,
    load_object,
    load_numpy_array_data,
    evaluate_models
)

from networksecurity.utils.ml_utils.metric.classification_metric import (
    get_classification_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier
)


# Configure local MLflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("NetworkSecurity")


class ModelTrainer:

    def __init__(
        self,
        model_trainer_config: ModelTrainerConfig,
        data_transformation_artifact: DataTransformationArtifact
    ):

        try:

            self.model_trainer_config = model_trainer_config

            self.data_transformation_artifact = (
                data_transformation_artifact
            )

        except Exception as e:
            raise NetworkSecurityException(e, sys)


    def track_mlflow(
        self,
        best_model,
        classificationmetric,
        run_name
    ):

        try:

            mlflow.set_experiment("NetworkSecurity")

            with mlflow.start_run(run_name=run_name):

                f1_score = classificationmetric.f1_score

                precision_score = classificationmetric.precision_score

                recall_score = classificationmetric.recall_score


                # Track model performance metrics

                mlflow.log_metric("f1_score", f1_score)

                mlflow.log_metric("precision", precision_score)

                mlflow.log_metric("recall_score", recall_score)


                # Track model name

                mlflow.log_param(
                    "model_name",
                    type(best_model).__name__
                )


                # Track model hyperparameters

                mlflow.log_params(best_model.get_params())


                # Temporarily skip MLflow model serialization
                # to avoid the skops untrusted types error

                # mlflow.sklearn.log_model(
                #     best_model,
                #     "model"
                # )

                logging.info(
                    f"MLflow tracking completed: {run_name}"
                )

        except Exception as e:
            raise NetworkSecurityException(e, sys)


    def train_model(self, X_train, y_train, x_test, y_test):

        models = {

            "Random Forest": RandomForestClassifier(verbose=1),

            "Decision Tree": DecisionTreeClassifier(),

            "Gradient Boosting": GradientBoostingClassifier(verbose=1),

            "Logistic Regression": LogisticRegression(
                verbose=1,
                max_iter=1000
            ),

            "AdaBoost": AdaBoostClassifier(),
        }


        # Define hyperparameters

        params = {

            "Decision Tree": {

                "criterion": [
                    "gini",
                    "entropy",
                    "log_loss"
                ]
            },

            "Random Forest": {

                "n_estimators": [8, 16, 32, 128, 256]
            },

            "Gradient Boosting": {

                "learning_rate": [0.1, 0.01, 0.05, 0.001],

                "subsample": [0.6, 0.7, 0.75, 0.85, 0.9],

                "n_estimators": [8, 16, 32, 64, 128, 256]
            },

            "Logistic Regression": {},

            "AdaBoost": {

                "learning_rate": [0.1, 0.01, 0.001],

                "n_estimators": [8, 16, 32, 64, 128, 256]
            }
        }


        # Evaluate all models

        model_report: dict = evaluate_models(
            X_train=X_train,
            y_train=y_train,
            X_test=x_test,
            y_test=y_test,
            models=models,
            param=params
        )


        # Get best model score

        best_model_score = max(
            sorted(model_report.values())
        )


        # Get best model name

        best_model_name = list(model_report.keys())[
            list(model_report.values()).index(best_model_score)
        ]


        # Get best model

        best_model = models[best_model_name]


        logging.info(f"Model Report: {model_report}")

        logging.info(f"Best Model: {best_model_name}")

        logging.info(f"Best Model Score: {best_model_score}")


        print("Model Report:", model_report)

        print("Best Model:", best_model_name)

        print("Best Model Score:", best_model_score)


        # Generate training predictions

        y_train_pred = best_model.predict(X_train)


        classification_train_metric = get_classification_score(
            y_true=y_train,
            y_pred=y_train_pred
        )


        # Track training metrics with MLflow

        self.track_mlflow(
            best_model,
            classification_train_metric,
            run_name="Training"
        )


        # Generate testing predictions

        y_test_pred = best_model.predict(x_test)


        classification_test_metric = get_classification_score(
            y_true=y_test,
            y_pred=y_test_pred
        )


        # Track testing metrics with MLflow

        self.track_mlflow(
            best_model,
            classification_test_metric,
            run_name="Testing"
        )


        # Load fitted preprocessing object

        preprocessor = load_object(
            file_path=self.data_transformation_artifact.transformed_object_file_path
        )


        # Create trained model directory

        model_dir_path = os.path.dirname(
            self.model_trainer_config.trained_model_file_path
        )

        os.makedirs(
            model_dir_path,
            exist_ok=True
        )


        # Combine preprocessing object and trained model

        Network_Model = NetworkModel(
            preprocessor=preprocessor,
            model=best_model
        )


        # Save combined model in Artifacts folder

        save_object(
            file_path=self.model_trainer_config.trained_model_file_path,
            obj=Network_Model
        )


        # Create final_model directory

        os.makedirs(
            "final_model",
            exist_ok=True
        )


        # Save final trained model

        save_object(
            file_path=os.path.join("final_model", "model.pkl"),
            obj=best_model
        )


        # Save fitted preprocessing object

        save_object(
            file_path=os.path.join("final_model", "preprocessor.pkl"),
            obj=preprocessor
        )


        logging.info("Final model and preprocessor saved successfully")


        # Create Model Trainer Artifact

        model_trainer_artifact = ModelTrainerArtifact(

            trained_model_file_path=(
                self.model_trainer_config.trained_model_file_path
            ),

            train_metric_artifact=classification_train_metric,

            test_metric_artifact=classification_test_metric
        )


        logging.info(
            f"Model Trainer Artifact: {model_trainer_artifact}"
        )


        return model_trainer_artifact


    def initiate_model_trainer(self) -> ModelTrainerArtifact:

        try:

            train_file_path = (
                self.data_transformation_artifact.transformed_train_file_path
            )

            test_file_path = (
                self.data_transformation_artifact.transformed_test_file_path
            )


            # Load transformed NumPy arrays

            train_arr = load_numpy_array_data(
                train_file_path
            )

            test_arr = load_numpy_array_data(
                test_file_path
            )


            # Separate training and testing features and targets

            x_train, y_train, x_test, y_test = (

                train_arr[:, :-1],

                train_arr[:, -1],

                test_arr[:, :-1],

                test_arr[:, -1]
            )


            # Execute model training

            model_trainer_artifact = self.train_model(
                x_train,
                y_train,
                x_test,
                y_test
            )


            return model_trainer_artifact

        except Exception as e:
            raise NetworkSecurityException(e, sys)