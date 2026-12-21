from data_loader import DataLoader
from exploration import DataExplorer


def main():
    # Step 1: load the data
    loader = DataLoader()
    train_df, test_df = loader.load()

    # Step 2: explore the training data
    explorer = DataExplorer(train_df)
    explorer.run()


if __name__ == "__main__":
    main()
