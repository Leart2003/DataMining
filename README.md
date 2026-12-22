# Data Mining Project

This project explores the UNSW-NB15 network intrusion dataset and demonstrates several data mining techniques. It downloads the training and test sets through `kagglehub`, analyzes the data, trains classification models, and evaluates unsupervised clustering.

## Features

- Loads the UNSW-NB15 training and test datasets
- Reports basic dataset information, statistics, missing values, duplicates, and class distributions
- Visualizes attack categories
- Compares Logistic Regression, Decision Tree, and Random Forest classifiers
- Evaluates models with cross-validation and test metrics
- Trains a Random Forest classifier for individual attack categories
- Applies K-Means clustering and compares it with the binary labels

## Requirements

- Python 3
- Kaggle account credentials configured for `kagglehub`

Install the required Python packages:

```bash
pip install kagglehub matplotlib pandas pyarrow scikit-learn
```

## Dataset

The project uses the [`dhoogla/unswnb15`](https://www.kaggle.com/datasets/dhoogla/unswnb15) dataset. `kagglehub` downloads the dataset automatically on the first run. An internet connection and valid Kaggle access are required.

## Usage

Run the exploratory entry point:

```bash
python main.py
```

This loads the training and test sets and prints dataset information, quality checks, statistics, and class distributions. It also creates `attack_categories.png`.

Run the complete data mining pipeline:

```bash
python data_mining_project.py
```

The full pipeline creates `model_results.csv` and may generate the following plots:

- `attack_categories.png`
- `confusion_matrix.png`
- `feature_importance.png`
- `clusters.png`

## Project Files

- `main.py` - entry point for exploratory data analysis
- `data_loader.py` - downloads and loads the training and test Parquet files
- `exploration.py` - prints EDA summaries and plots attack categories
- `data_mining_project.py` - preprocessing, classification, feature analysis, and clustering
- `attack_categories.png` - example attack-category visualization
