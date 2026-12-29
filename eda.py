
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output directory
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("data/Iris.csv")

# Remove unnecessary ID column
df = df.drop(columns=["Id"])

# Set visualization style
sns.set_style("whitegrid")

# =====================================
# 1. SPECIES DISTRIBUTION
# =====================================

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="Species", hue="Species", legend=False)

plt.title("Distribution of Iris Species")
plt.xlabel("Species")
plt.ylabel("Count")

plt.tight_layout()
plt.savefig("outputs/species_distribution.png")
plt.show()


# =====================================
# 2. FEATURE DISTRIBUTIONS
# =====================================

features = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm"
]

df[features].hist(figsize=(10, 8), bins=15, edgecolor="black")

plt.suptitle("Distribution of Iris Flower Measurements")

plt.tight_layout()
plt.savefig("outputs/feature_distributions.png")
plt.show()


# =====================================
# 3. SPECIES COMPARISON
# =====================================

sns.pairplot(df, hue="Species", diag_kind="hist")

plt.savefig("outputs/species_comparison.png")
plt.show()


# =====================================
# 4. CORRELATION HEATMAP
# =====================================

plt.figure(figsize=(8, 6))

correlation = df[features].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.show()


print("EDA completed successfully!")
print("Visualizations saved inside outputs folder.")
