# App User Behavior Segmentation

Mini Project 4: grouping app users by their usage behaviour with K-Means clustering (unsupervised learning).

## About the project
The dataset has activity data for 50,000 app users (sessions, session time, engagement score, clicks, purchases, last login and so on), but there is no column that says what type of user someone is. So I used K-Means clustering to group similar users together. Then I studied each group to find the highly engaged users and the users who might stop using the app.

## Files
| File | What it does |
|---|---|
| `step1_data_cleaning.py` | Checks the data, removes duplicates, fills missing values, handles outliers |
| `step2_eda.py` | Graphs: histograms, boxplots, count plots, correlation heatmap |
| `step3_feature_scaling.py` | Selects the behaviour features and scales them with StandardScaler |
| `step4_clustering.py` | Elbow method to find k, trains K-Means, evaluates the clusters |
| `step5_cluster_analysis.py` | PCA graph, cluster profiles, user list for each cluster, business actions |

Run them in order:
```
pip install -r requirements.txt
python step1_data_cleaning.py
python step2_eda.py
python step3_feature_scaling.py
python step4_clustering.py
python step5_cluster_analysis.py
```
Put the dataset in the `data/` folder as `app_user_behavior.csv` first.

## Steps followed
1. **Data cleaning**: filled missing numeric values with the median and text values with the most common value, removed duplicate rows, and capped outliers at the 1st and 99th percentile.
2. **EDA**: looked at the distribution of each feature and the correlation between features.
3. **Feature selection**: used the usage-related numeric columns and removed columns that were more than 90% correlated with another column.
4. **Scaling**: used StandardScaler, because K-Means works on distance and features like minutes and clicks have very different ranges.
5. **Elbow method**: plotted inertia for k = 2 to 10. The bend is at k = 4, and the silhouette score was also highest there.
6. **K-Means**: trained with k = 4 and gave every user a cluster number.
7. **Evaluation**: there are no labels, so I used the Silhouette score, Davies-Bouldin index and Calinski-Harabasz score.
8. **PCA**: reduced the data to 2 components to see the clusters on a graph.
9. **Profiling**: compared the average values of each cluster and saved the list of users in each cluster.

## Clusters found
| Cluster | Type | Behaviour | What the business can do |
|---|---|---|---|
| 0 | High Engagement | Uses the app often, long sessions, low churn risk | Loyalty rewards, premium offers, referral program |
| 1 | Moderate Engagement | Regular but average use | Recommendations and tips to increase usage |
| 2 | Low Engagement / At-Risk | Rarely logs in, short sessions, high churn risk | Win-back offers, reminders, feedback survey |
| 3 | Occasional Users | Uses the app sometimes, not regularly | Reminders, weekly updates, streak rewards |

## Results
- Silhouette Score: ____
- Davies-Bouldin Score: ____
- Calinski-Harabasz Score: ____
- High: __% | Moderate: __% | At-Risk: __% | Occasional: __%

![clusters](images/pca_clusters.png)

## Tools used
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

## Author
Sivanantham Chidambaram
