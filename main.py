import pandas as pd

# Load dataset
df = pd.read_csv("data/Iris.csv")

# Display first five rows
print("\nFIRST FIVE ROWS")
print(df.head())

# Dataset information
print("\nDATASET INFORMATION")
print(df.info())

# Dataset shape
print("\nDATASET SHAPE")
print(df.shape)

# Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())

# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Species distribution
print("\nSPECIES DISTRIBUTION")
print(df["Species"].value_counts())