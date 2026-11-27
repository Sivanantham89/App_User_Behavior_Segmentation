# Step 2 - Exploratory Data Analysis

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/cleaned_data.csv", dtype={"user_id": str})
os.makedirs("images", exist_ok=True)
sns.set_style("whitegrid")

num_cols = df.select_dtypes(include="number").columns
cat_cols = df.select_dtypes(exclude="number").columns.drop("user_id")

# histogram of each numeric column
df[num_cols].hist(figsize=(16, 12), bins=30, color="steelblue", edgecolor="black")
plt.suptitle("Distribution of Numeric Features")
plt.tight_layout()
plt.savefig("images/histograms.png")
plt.show()

# boxplots to check outliers
plt.figure(figsize=(16, 8))
for i, col in enumerate(num_cols):
    plt.subplot(3, (len(num_cols) + 2) // 3, i + 1)
    sns.boxplot(y=df[col], color="lightgreen")
    plt.title(col, fontsize=9)
    plt.ylabel("")
plt.tight_layout()
plt.savefig("images/boxplots.png")
plt.show()

# count plots for categorical columns
for col in cat_cols:
    if df[col].nunique() <= 10:
        plt.figure(figsize=(6, 4))
        sns.countplot(x=df[col], order=df[col].value_counts().index)
        plt.title(f"Users by {col}")
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.savefig(f"images/count_{col}.png")
        plt.show()

# correlation heatmap
plt.figure(figsize=(12, 9))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("images/correlation.png")
plt.show()

# a few relationships between engagement features
if "sessions_per_week" in df.columns and "engagement_score" in df.columns:
    plt.figure(figsize=(7, 5))
    sns.scatterplot(data=df.sample(3000, random_state=1), x="sessions_per_week", y="engagement_score", alpha=0.5)
    plt.title("Sessions per Week vs Engagement Score")
    plt.savefig("images/sessions_vs_engagement.png")
    plt.show()
