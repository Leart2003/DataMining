import os

import kagglehub
import pandas as pd


class DataLoader:
    """Downloads the dataset and reads the train and test files."""

    def __init__(self):
        self.dataset_name = "dhoogla/unswnb15"

    def load(self):
        path = kagglehub.dataset_download(self.dataset_name)

        train_path = os.path.join(path, "UNSW_NB15_training-set.parquet")
        test_path = os.path.join(path, "UNSW_NB15_testing-set.parquet")

        train_df = pd.read_parquet(train_path)
        test_df = pd.read_parquet(test_path)

        return train_df, test_df
