# Step 4 - Finding number of clusters and K-Means Clustering

import time
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

scaled_df = pd.read_csv("data/scaled_data.csv", dtype={"user_id": str})
X = scaled_df.drop(columns="user_id")

# silhouette is slow on 50k rows, so use a sample of 10000 for it
sample = X.sample(10000, random_state=42)

# Elbow method
inertia = []
sil_scores = []
k_values = range(2, 11)

for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X)
    inertia.append(km.inertia_)
    sil_scores.append(silhouette_score(sample, km.predict(sample)))
    print(f"k={k}  inertia={km.inertia_:.0f}  silhouette={sil_scores[-1]:.3f}")

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(k_values, inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of clusters")
plt.ylabel("Inertia")

plt.subplot(1, 2, 2)
plt.plot(k_values, sil_scores, marker="o", color="green")
plt.title("Silhouette Score")
plt.xlabel("Number of clusters")
plt.ylabel("Score")
plt.tight_layout()
plt.savefig("images/elbow_method.png")
plt.show()

# from the elbow graph the bend is at k = 4
k = 4
start = time.time()
kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
labels = kmeans.fit_predict(X)
print(f"\nK-Means trained in {time.time() - start:.2f} seconds")

# evaluation (we don't have labels, so we use these scores)
print("\nModel Evaluation")
print("Silhouette Score    :", round(silhouette_score(sample, kmeans.predict(sample)), 3))
print("Davies-Bouldin Score:", round(davies_bouldin_score(X, labels), 3))
print("Calinski-Harabasz   :", round(calinski_harabasz_score(X, labels), 1))

# kmeans gives cluster numbers in random order, so rename them by engagement level.
# higher sessions/engagement = good, higher days since login / churn risk = bad
negative_cols = [c for c in X.columns if "days_since" in c or "churn" in c]
centers = pd.DataFrame(kmeans.cluster_centers_, columns=X.columns)
centers["score"] = centers.drop(columns=negative_cols).mean(axis=1)
if len(negative_cols) > 0:
    centers["score"] = centers["score"] - centers[negative_cols].mean(axis=1)
order = centers["score"].sort_values(ascending=False).index.tolist()

# order = [highest, 2nd, 3rd, lowest]
# 0 = High, 1 = Moderate, 2 = Low / At-Risk (lowest), 3 = Occasional (3rd)
new_label = {order[0]: 0, order[1]: 1, order[3]: 2, order[2]: 3}

df = pd.read_csv("data/cleaned_data.csv", dtype={"user_id": str})
df["cluster"] = [new_label[l] for l in labels]

segment_names = {0: "High Engagement", 1: "Moderate Engagement",
                 2: "Low Engagement / At-Risk", 3: "Occasional Users"}
df["segment"] = df["cluster"].map(segment_names)

print("\nUsers in each cluster:")
print(df["segment"].value_counts())

df.to_csv("data/clustered_users.csv", index=False)
joblib.dump(kmeans, "kmeans_model.pkl")
joblib.dump(new_label, "label_map.pkl")
