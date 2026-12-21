import os

import kagglehub
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, adjusted_rand_score,
                             classification_report, f1_score, precision_score, recall_score)
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42

# ---------- 1. Ngarkimi i te dhenave ----------
path = kagglehub.dataset_download("dhoogla/unswnb15")
train_df = pd.read_parquet(os.path.join(path, "UNSW_NB15_training-set.parquet"))
test_df = pd.read_parquet(os.path.join(path, "UNSW_NB15_testing-set.parquet"))

# ---------- 2. Eksplorimi (EDA) ----------
print("Train:", train_df.shape, "| Test:", test_df.shape)
print(train_df.dtypes)
print("Vlera qe mungojne:", train_df.isnull().sum().sum())
print("Duplikate:", train_df.duplicated().sum())
print(train_df.describe().T)
print(train_df["label"].value_counts())
print(train_df["attack_cat"].value_counts())

train_df["attack_cat"].value_counts().plot(kind="bar", title="Kategorite e sulmeve (train)")
plt.tight_layout()
plt.savefig("attack_categories.png")
plt.close()

# ---------- 3. Parapergatitja ----------
# attack_cat hiqet nga features, sepse e zbulon pergjigjen (data leakage)
X_train = train_df.drop(columns=["label", "attack_cat"])
X_test = test_df.drop(columns=["label", "attack_cat"])
y_train = train_df["label"]
y_test = test_df["label"]

categorical = X_train.select_dtypes(include=["category", "object", "string"]).columns.tolist()
numeric = [c for c in X_train.columns if c not in categorical]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
])

# ---------- 4. Klasifikimi: normal (0) apo sulm (1) ----------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE),
}

results = []
pipelines = {}
for name, model in models.items():
    print(f"\nDuke trajnuar: {name}")
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    # Cross-validation vetem ne train, per te zgjedhur modelin
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=3, scoring="f1").mean()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    pipelines[name] = pipe
    results.append({
        "Modeli": name,
        "CV F1": cv_f1,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
    })

results_df = pd.DataFrame(results).sort_values("CV F1", ascending=False)
print("\n", results_df.to_string(index=False))
results_df.to_csv("model_results.csv", index=False)

best_name = results_df.iloc[0]["Modeli"]
best = pipelines[best_name]
best_pred = best.predict(X_test)
print(f"\nModeli me i mire: {best_name}")
print(classification_report(y_test, best_pred, target_names=["Normal", "Sulm"]))

ConfusionMatrixDisplay.from_predictions(y_test, best_pred, display_labels=["Normal", "Sulm"])
plt.title(best_name)
plt.savefig("confusion_matrix.png")
plt.close()

# ---------- 5. Cilat atribute jane me te rendesishme ----------
forest = pipelines["Random Forest"]
importances = pd.Series(
    forest.named_steps["model"].feature_importances_,
    index=forest.named_steps["prep"].get_feature_names_out(),
).sort_values(ascending=False).head(15)

importances.sort_values().plot(kind="barh", title="15 atributet me te rendesishme")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

# ---------- 6. Klasifikimi sipas llojit te sulmit ----------
multi = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                     class_weight="balanced", random_state=RANDOM_STATE)),
])
multi.fit(X_train, train_df["attack_cat"].astype(str))
print("\nKlasifikimi sipas kategorise se sulmit:")
print(classification_report(test_df["attack_cat"].astype(str), multi.predict(X_test), zero_division=0))

# ---------- 7. Clustering (K-Means, pa perdorur etiketat) ----------
X_prepared = preprocessor.fit_transform(X_train)
if hasattr(X_prepared, "toarray"):
    X_prepared = X_prepared.toarray()

clusters = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE).fit_predict(X_prepared)
print(pd.crosstab(clusters, y_train, rownames=["Cluster"], colnames=["Label"]))
print("Adjusted Rand Index:", adjusted_rand_score(y_train, clusters))

points = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_prepared)
plt.scatter(points[:, 0], points[:, 1], c=clusters, s=2)
plt.title("K-Means (PCA 2D)")
plt.savefig("clusters.png")
plt.close()
