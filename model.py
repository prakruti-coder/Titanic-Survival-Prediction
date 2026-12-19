
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

# 1. Load datasets
train_data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")

print("Dataset loaded successfully!")

# 2. Select useful features
features = ["Pclass", "Sex", "Age", "SibSp",
            "Parch", "Fare", "Embarked"]

X = train_data[features]
y = train_data["Survived"]
X_test = test_data[features]

# 3. Separate numerical and categorical columns
numeric_features = ["Pclass", "Age", "SibSp",
                    "Parch", "Fare"]

categorical_features = ["Sex", "Embarked"]

# 4. Handle missing values and encode categories
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 5. Split data for model evaluation
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. Define machine learning algorithms
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

results = {}
best_accuracy = -1
best_name = None
best_model = None

# 7. Train and evaluate models
for name, algorithm in models.items():

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", algorithm)
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)
    accuracy = accuracy_score(y_val, predictions)

    results[name] = accuracy

    print("\n------------------------------")
    print("Model:", name)
    print("Validation Accuracy:",
          round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(
        y_val, predictions, zero_division=0
    ))

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_name = name
        best_model = model

# 8. Plot confusion matrix for best model
print("\nBest Model:", best_name)
print("Best Validation Accuracy:",
      round(best_accuracy * 100, 2), "%")

ConfusionMatrixDisplay.from_estimator(
    best_model, X_val, y_val,
    display_labels=["Not Survived", "Survived"]
)

plt.title("Titanic Survival - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# 9. Compare model accuracy
plt.figure(figsize=(8, 5))
plt.bar(results.keys(), results.values())
plt.title("Machine Learning Model Comparison")
plt.xlabel("Algorithm")
plt.ylabel("Validation Accuracy")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()

# 10. Retrain best model on all training data
best_model.fit(X, y)

# 11. Predict survival for test dataset
test_predictions = best_model.predict(X_test)

submission = pd.DataFrame({
    "PassengerId": test_data["PassengerId"],
    "Survived": test_predictions
})

submission.to_csv("submission.csv", index=False)

print("\nPrediction Examples:")
print(submission.head(10))

print("\nFiles created:")
print("1. confusion_matrix.png")
print("2. model_comparison.png")
print("3. submission.csv")

print("\nMachine Learning project completed successfully!")
