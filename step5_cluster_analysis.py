# Step 5 - PCA Visualization, Cluster Profiling and Business Insights

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

df = pd.read_csv("data/clustered_users.csv", dtype={"user_id": str})
scaled_df = pd.read_csv("data/scaled_data.csv", dtype={"user_id": str})
X = scaled_df.drop(columns="user_id")
features = X.columns.tolist()
order = ["High Engagement", "Moderate Engagement", "Low Engagement / At-Risk", "Occasional Users"]

# ---------- PCA ----------
pca = PCA(n_components=2)
pcs = pca.fit_transform(X)
df["pc1"] = pcs[:, 0]
df["pc2"] = pcs[:, 1]
print("Variance explained by 2 components:", round(pca.explained_variance_ratio_.sum() * 100, 1), "%")

plt.figure(figsize=(9, 6))
sns.scatterplot(data=df.sample(15000, random_state=1), x="pc1", y="pc2",
                hue="segment", hue_order=order, s=10, alpha=0.6)
plt.title("User Clusters (PCA)")
plt.legend(loc="best")
plt.tight_layout()
plt.savefig("images/pca_clusters.png")
plt.show()

# ---------- Cluster size ----------
counts = df["segment"].value_counts().reindex(order)
print("\nNumber of users in each segment:")
print(counts)

plt.figure(figsize=(6, 6))
plt.pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90)
plt.title("Share of Users in Each Segment")
plt.savefig("images/segment_share.png")
plt.show()

# ---------- Cluster profile ----------
profile = df.groupby("segment")[features].mean().reindex(order).round(2)
print("\nAverage values in each segment:")
print(profile.T)
profile.to_csv("cluster_profile.csv")

# heatmap compares each segment to the overall average
profile_scaled = (profile - df[features].mean()) / df[features].std()
plt.figure(figsize=(12, 4))
sns.heatmap(profile_scaled, annot=True, fmt=".2f", cmap="RdYlGn", center=0)
plt.title("Segment Profile (compared to average user)")
plt.xticks(rotation=40, ha="right")
plt.tight_layout()
plt.savefig("images/cluster_profile_heatmap.png")
plt.show()

# boxplot of main features for each cluster
main_features = features[:6]
plt.figure(figsize=(15, 8))
for i, col in enumerate(main_features):
    plt.subplot(2, 3, i + 1)
    sns.boxplot(data=df, x="cluster", y=col, showfliers=False)
    plt.title(col)
plt.tight_layout()
plt.savefig("images/features_by_cluster.png")
plt.show()

# ---------- user lists for each segment ----------
os.makedirs("segments", exist_ok=True)
for cluster_no, seg in enumerate(order):
    users = df[df["segment"] == seg]
    file_name = seg.lower().replace(" / ", "_").replace(" ", "_")
    users.drop(columns=["pc1", "pc2"]).to_csv(f"segments/cluster{cluster_no}_{file_name}.csv", index=False)
    print(f"\nCluster {cluster_no} - {seg}: {len(users)} users")
    print("Sample user IDs:", users["user_id"].head(5).tolist())

# ---------- business actions ----------
actions = {
    "High Engagement": "Loyalty rewards, premium plan offers, referral program, early access to new features",
    "Moderate Engagement": "Personalized recommendations and feature tips to increase their usage",
    "Low Engagement / At-Risk": "Win-back emails/notifications, discount offers, feedback survey to find problems",
    "Occasional Users": "Reminders at the right time, weekly content updates, streak rewards to build a habit",
}

summary = pd.DataFrame({
    "users": counts,
    "percentage": (counts / len(df) * 100).round(1),
    "action": [actions[s] for s in order],
})
print("\nBusiness Actions:")
print(summary)
summary.to_csv("segment_actions.csv")
