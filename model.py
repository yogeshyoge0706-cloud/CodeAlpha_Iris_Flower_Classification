
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================================
# 1. LOAD DATASET
# =========================================

df = pd.read_csv("data/Iris.csv")

# Remove unnecessary ID column
df = df.drop(columns=["Id"])

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# =========================================
# 2. FEATURE SELECTION
# =========================================

X = df.drop(columns=["Species"])
y = df["Species"]

print("\nInput features:")
print(X.head())

print("\nTarget labels:")
print(y.head())


# =========================================
# 3. SPLIT DATASET
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# =========================================
# 4. CREATE ML MODELS
# =========================================

models = {

    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}


# =========================================
# 5. TRAIN AND EVALUATE
# =========================================

results = []
trained_models = {}

print("\nMODEL PERFORMANCE")

for name, model in models.items():

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    predictions = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, predictions)

    results.append({
        "Model": name,
        "Accuracy": accuracy
    })

    trained_models[name] = model

    print("\n", name)
    print("Accuracy:", round(accuracy * 100, 2), "%")


# =========================================
# 6. COMPARE MODELS
# =========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))


# =========================================
# 7. SELECT BEST MODEL
# =========================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)


# =========================================
# 8. CLASSIFICATION REPORT
# =========================================

y_pred = best_model.predict(X_test)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# =========================================
# 9. CONFUSION MATRIX
# =========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=best_model.classes_
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=best_model.classes_,
    yticklabels=best_model.classes_
)

plt.title("Confusion Matrix - " + best_model_name)
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")

plt.tight_layout()

os.makedirs("outputs", exist_ok=True)

plt.savefig("outputs/confusion_matrix.png")
plt.show()


# =========================================
# 10. SAVE BEST MODEL
# =========================================

joblib.dump(
    best_model,
    "outputs/best_iris_model.pkl"
)

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\nBest model saved successfully!")
print("Model comparison saved successfully!")
