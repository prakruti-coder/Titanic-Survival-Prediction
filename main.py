
import pandas as pd

# Load datasets
train_data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")

print("===== TITANIC SURVIVAL PREDICTION =====")

print("\nTRAIN DATA - First 5 Rows")
print(train_data.head())

print("\nTEST DATA - First 5 Rows")
print(test_data.head())

print("\nTrain Dataset Shape:", train_data.shape)
print("Test Dataset Shape:", test_data.shape)

print("\nMissing Values in Training Data")
print(train_data.isnull().sum())

print("\nSurvival Count")
print(train_data["Survived"].value_counts())

print("\nCode executed successfully!")
