
# ============================================================
# CUSTOMER DEMOGRAPHICS STUDY
# CODTECH DATA ANALYTICS INTERNSHIP
# PROJECT 1 OF 4
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Mall_Customers.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 65)
print("             CUSTOMER DEMOGRAPHICS STUDY")
print("             CODTECH DATA ANALYTICS")
print("=" * 65)

# ============================================================
# 2. LOAD DATASET
# ============================================================

try:
    df = pd.read_csv(DATA_PATH)
    print("\nDataset loaded successfully!")

except FileNotFoundError:
    print("\nERROR: Dataset file not found!")
    print("Place Mall_Customers.csv inside the data folder.")
    raise SystemExit

# ============================================================
# 3. INITIAL DATA EXPLORATION
# ============================================================

print("\nFIRST FIVE CUSTOMER RECORDS")
print(df.head())

print("\nDATASET DIMENSIONS")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nDATASET INFORMATION")
df.info()

print("\nSTATISTICAL SUMMARY")
print(df.describe())

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE RECORDS:", df.duplicated().sum())

# Check required columns
required_columns = [
    "CustomerID",
    "Gender",
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

# ============================================================
# 4. CUSTOMER GENDER DISTRIBUTION
# ============================================================

print("\n" + "=" * 55)
print("CUSTOMER GENDER DISTRIBUTION")
print("=" * 55)

gender_counts = df["Gender"].value_counts()

print(gender_counts)

gender_percentages = (
    df["Gender"].value_counts(normalize=True) * 100
).round(2)

print("\nGender Percentages")
print(gender_percentages)

# ============================================================
# 5. CUSTOMER AGE ANALYSIS
# ============================================================

print("\n" + "=" * 55)
print("CUSTOMER AGE ANALYSIS")
print("=" * 55)

print("Average Age:", round(df["Age"].mean(), 2))
print("Youngest Customer:", df["Age"].min())
print("Oldest Customer:", df["Age"].max())
print("Median Age:", df["Age"].median())

# ============================================================
# 6. ANNUAL INCOME ANALYSIS
# ============================================================

print("\n" + "=" * 55)
print("ANNUAL INCOME ANALYSIS")
print("=" * 55)

print("Average Income:", round(df["Annual Income (k$)"].mean(), 2))
print("Minimum Income:", df["Annual Income (k$)"].min())
print("Maximum Income:", df["Annual Income (k$)"].max())

# ============================================================
# 7. SPENDING SCORE ANALYSIS
# ============================================================

print("\n" + "=" * 55)
print("SPENDING SCORE ANALYSIS")
print("=" * 55)

print(
    "Average Spending Score:",
    round(df["Spending Score (1-100)"].mean(), 2)
)

print("Highest Spending Score:", df["Spending Score (1-100)"].max())
print("Lowest Spending Score:", df["Spending Score (1-100)"].min())

# ============================================================
# 8. CORRELATION ANALYSIS
# ============================================================

print("\n" + "=" * 55)
print("CORRELATION ANALYSIS")
print("=" * 55)

correlation = df[
    ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
].corr()

print(correlation.round(3))

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Customer Demographics Correlation Matrix")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=300)
plt.show()
plt.close()

# ============================================================
# 9. DATA VISUALIZATION
# ============================================================

print("\nGenerating customer demographic visualizations...")

# 1. Age Distribution

plt.figure(figsize=(8, 5))

sns.histplot(
    df["Age"],
    bins=15,
    kde=True
)

plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "age_distribution.png", dpi=300)
plt.show()
plt.close()

# 2. Annual Income Distribution

plt.figure(figsize=(8, 5))

sns.histplot(
    df["Annual Income (k$)"],
    bins=15,
    kde=True
)

plt.title("Annual Income Distribution")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Number of Customers")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "income_distribution.png", dpi=300)
plt.show()
plt.close()

# 3. Gender Distribution

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Gender"
)

plt.title("Customer Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Customers")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "gender_distribution.png", dpi=300)
plt.show()
plt.close()

# 4. Spending Score Distribution

plt.figure(figsize=(8, 5))

sns.histplot(
    df["Spending Score (1-100)"],
    bins=15,
    kde=True
)

plt.title("Customer Spending Score Distribution")
plt.xlabel("Spending Score")
plt.ylabel("Number of Customers")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "spending_distribution.png", dpi=300)
plt.show()
plt.close()

# 5. Income vs Spending Score

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Gender",
    s=80
)

plt.title("Annual Income vs Spending Score")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "income_vs_spending.png", dpi=300)
plt.show()
plt.close()

print("Demographic visualizations generated successfully!")

# ============================================================
# 10. CUSTOMER SEGMENTATION USING K-MEANS
# ============================================================

print("\n" + "=" * 55)
print("CUSTOMER SEGMENTATION USING K-MEANS")
print("=" * 55)

X = df[
    [
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
]

# Standardize features
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# K-Means model
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

df["Customer Segment"] = kmeans.fit_predict(X_scaled)

print("\nCUSTOMER SEGMENT DISTRIBUTION")

print(
    df["Customer Segment"]
    .value_counts()
    .sort_index()
)

# ============================================================
# 11. CUSTOMER SEGMENT PROFILES
# ============================================================

print("\n" + "=" * 55)
print("CUSTOMER SEGMENT PROFILES")
print("=" * 55)

segment_analysis = df.groupby("Customer Segment").agg(
    Total_Customers=("CustomerID", "count"),
    Average_Age=("Age", "mean"),
    Average_Income=("Annual Income (k$)", "mean"),
    Average_Spending_Score=("Spending Score (1-100)", "mean")
).round(2)

print(segment_analysis)

# ============================================================
# 12. CUSTOMER SEGMENT VISUALIZATION
# ============================================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Customer Segment",
    palette="viridis",
    s=100
)

plt.title("Customer Segmentation Using K-Means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(title="Customer Segment")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "customer_segmentation.png",
    dpi=300
)

plt.show()
plt.close()

# ============================================================
# 13. CUSTOMER BUSINESS CATEGORY IDENTIFICATION
# ============================================================

print("\n" + "=" * 55)
print("CUSTOMER BUSINESS INSIGHTS")
print("=" * 55)


def identify_segment(row):

    income = row["Average_Income"]
    spending = row["Average_Spending_Score"]

    if income >= 60 and spending >= 60:
        return "High Value Customers"

    elif income >= 60 and spending < 40:
        return "Low Spending Affluent Customers"

    elif income < 40 and spending >= 60:
        return "Potential Premium Customers"

    elif income < 40 and spending < 40:
        return "Budget Customers"

    else:
        return "Average Customers"


segment_analysis["Customer Category"] = segment_analysis.apply(
    identify_segment,
    axis=1
)

print("\nBUSINESS CUSTOMER CATEGORIES")
print(segment_analysis)

# ============================================================
# 14. SEGMENT BUSINESS RECOMMENDATIONS
# ============================================================

recommendations = {
    "High Value Customers":
        "Introduce loyalty rewards and premium membership programs.",

    "Low Spending Affluent Customers":
        "Use personalized offers and targeted promotional campaigns.",

    "Potential Premium Customers":
        "Recommend premium products and attractive upgrade offers.",

    "Budget Customers":
        "Provide affordable product bundles and seasonal discounts.",

    "Average Customers":
        "Use cross-selling strategies and personalized recommendations."
}

segment_analysis["Business Recommendation"] = (
    segment_analysis["Customer Category"].map(recommendations)
)

print("\nBUSINESS RECOMMENDATIONS")

for segment_id, row in segment_analysis.iterrows():

    print(f"\nSegment {segment_id}: {row['Customer Category']}")

    print(
        "Recommendation:",
        row["Business Recommendation"]
    )

# ============================================================
# 15. EXPORT ANALYTICAL REPORTS
# ============================================================

# Export customer-level dataset with segment labels

df.to_csv(
    OUTPUT_DIR / "customer_segmented_data.csv",
    index=False
)

# Export segment-level analysis

segment_analysis.to_csv(
    OUTPUT_DIR / "customer_segment_report.csv"
)

# Export correlation matrix

correlation.to_csv(
    OUTPUT_DIR / "correlation_report.csv"
)

# Export gender distribution

gender_counts.to_csv(
    OUTPUT_DIR / "gender_distribution_report.csv"
)

print("\n" + "=" * 65)
print("             PROJECT EXECUTION COMPLETED")
print("=" * 65)

print("\nGenerated Reports:")

for file in OUTPUT_DIR.iterdir():

    if file.is_file():
        print("-", file.name)

print("\nCustomer Demographics Study completed successfully!")
