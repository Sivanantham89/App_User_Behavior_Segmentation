# Step 3 - Feature Selection and Scaling

import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/cleaned_data.csv", dtype={"user_id": str})

# take only the numeric behaviour columns, leave out id and demographic columns like age
num_cols = df.select_dtypes(include="number").columns.tolist()
not_needed = ["age"]
features = [col for col in num_cols if col not in not_needed]

# remove features that are almost the same as another feature (correlation above 0.9)
corr = df[features].corr().abs()
to_drop = []
for i in range(len(features)):
    for j in range(i + 1, len(features)):
        if corr.iloc[i, j] > 0.9 and features[j] not in to_drop:
            to_drop.append(features[j])

features = [f for f in features if f not in to_drop]
print("Dropped because of high correlation:", to_drop)
print("Features used for clustering:", features)

# scaling - so that all features have same range (mean 0, std 1)
scaler = StandardScaler()
scaled = scaler.fit_transform(df[features])

scaled_df = pd.DataFrame(scaled, columns=features)
scaled_df.insert(0, "user_id", df["user_id"].values)
scaled_df.to_csv("data/scaled_data.csv", index=False)

joblib.dump(scaler, "scaler.pkl")
joblib.dump(features, "features.pkl")

print(scaled_df.describe().round(2))
