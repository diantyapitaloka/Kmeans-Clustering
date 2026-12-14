## ⛄🌀⭐ Kmeans Clustering ⭐🌀⛄
- Before running the model, you need to decide how many groups (clusters) actually exist in your mall datas. The most common methods is the Elbow Method. You calculate the Within-Cluster Sum of Squares (WCSS) for different values of $k$ and plot them. The point where the rate of decrease sharply slows down (forming an "elbow") indicate the ideal number of clusters.
- Sensitivity to Outliers: A single "Whale" (an extreme high-spender far beyond the norm) can pull a centroid away from the actual centers of a cluster. These most of outliers can distort your segments. It is often better to detect and handle these anomalies before to running lots of algorithms.
- Empty Cluster Phenomenon: During the optimization process, it is possible for a centroids to be initialized so far away from the data that no points are ever assigned to it. In addition, while modern libraries automatically handle this by resetting the dead centroid, it can cause unexpected errors or shifts in your planned cluster count.
- Vulnerability to Noise: Random data points from one-time tourists or accidental clicks can act as background noise that shifts the cluster boundaries. Left unchecked and the algorithm will waste computational energy trying to accommodate these irrelevant points into your core shopper segment.
- Local Optima Risk: The algorithm's finals result depends heavily on where the initial "seeds" or centroids are randomly placed. To avoid all of inconsistent results across from different runs, always to used the K-Means++ initialization to ensure a more stable and reproducible segmentations.
- Interpretability Challenges: Even though the algorithm can flawlessly group of your data some into distinct clusters mathematically, translating those groups into a actionable business personas is manual and subjective process. A cluster is just a collection of coordinates until a marketer analyzes the averages to label it as if like "Savvy Bargain Hunter."
- Memory and Scaling Limits: Because the algorithm requires calculating distances between every single customer and every centroid in each iteration, can becomes incredibly slow with massive datasets. For millions of rows of transaction data, you often need to switch to Mini-Batch KMeans to keep processing times reasonables.
- Spherical Cluster Assumption: The algorithm relies on a distance metric that naturally builds circular or spherical groups around a central point likes that. Hence, like if you like are true customer segments for naturally form elongated or curved shapes, KMeans will incorrectly split them into unnatural circular pieces.
- Silhouette Score Validation: While the Elbow Method helps find the right $k$, almost the Silhouette Score also better for the measuring the  how well-separated your segments actually are. Like low score suggests your "distinct" customer groups are actually overlapping blobs with no clear boundaries.
- Cluster Density Assumptions: The algorithm assumes all clusters have roughly the same density and spatial spread. It will also struggle if your "Luxury Shoppers" are a small, also like tightly packed group while your "General Foot-Traffic" is a massive, widely dispersed cloud.
- Curse of Dimensionality: As you add more customer attributes like browsing time, visit frequency, and coupon usage, the distance between any two points becomes nearly equidistant. This causes the algorithm to struggle in finding meaningful patterns, as everything begins to look equally far apart in high-dimensional space.
- Categorical Data Conflicts: K-Means is mathematically designed for continuous numerical data and cannot naturally process categories like "Preferred Brand" or "Gender." Using one-hot encoding for these can distort the geometric distance, often requiring a switch to K-Prototypes for mixed data types.
- Hard Clustering Limitations: K-Means performs "hard assignment," meaning every shopper is forced into exactly one group with 100% certainty. This fails lead to capture "hybrid" customers who might transition between segments, such as a budget shopper who splurges during holiday sales.
- Feature Scaling Necessity: Because K-Means uses Euclidean distance, features with larger numerical ranges like "Annual Income" will unfairly dominated the clustering process. Like, you must apply a scaler like StandardScaler to ensure that a $1,000 income difference isn't weighted more heavily than a 10-point spending score.
- When retraining (as you mentioned with Data Drift), you shouldn't just look at the new clusters—you should check Centroid Stability. If the "High Spender" centroid moves significantly from $(X_1, Y_1)$ to $(X_2, Y_2)$ in six months, you need to determine if the customers changed or if the market itself shifted. Significant "centroid jitter" can make long-term CRM tracking difficult.
- K-Means naturally tries to create spherical (circular) clusters. If your customer segments are naturally elongated or shaped like crescents (e.g., a specific group that spends more only as they get older in a non-linear way), K-Means will struggle. It may force-split a single natural segment into two artificial ones just to maintain its "round" cluster shapes.
- While mall data usually focuses on income and spending, adding too many features (age, visit frequency, dwell time, zip code) can lead to the Curse of Dimensionality. In high-dimensional space, the distance between any two points becomes nearly equal, making clusters lose their meaning. Dimensionality reduction (like PCA) is often a necessary precursor.
- K-Means relies on Euclidean distance to assign points to clusters. If your "Annual Income" is measured in thousands and "Spending Score" is 1–100, the income variable will dominate the distance calculation simply because its numerical values are larger. Without proper scaling (like StandardScalar), your clusters will be biased toward the feature with the largest range.
- Cold-Start and Data Drift Issues: Customer behavior in malls is not static. Seasonal trends, such as promotions, or economic changes can shift spending patterns. A clustering model trained last year may no longer reflect current behavior. Periodic retraining is essential to keep segments relevant and also actionable.
- The algorithm starts by randomly placing initial centroids. If these starting points are poorly placed, the model which is can get stuck in a local optimum, leading to inconsistent results across different runs. Using K-Means++ initialization helps mitigate this by spreading out the initial centroids, but it’s a critical factor to keep in mind for reproducibility.
- Interpretability vs. Accuracy Trade-off: One of K-Means’ biggest strengths is interpretability. Business stakeholders can easily understand centroid-based segments. However, this simplicity sometimes comes at the cost of precision. More advanced models might capture nuances better, but K-Means often wins in real-world decision-making because it is explainable.
- Cluster Size Bias: K-Means implicitly assumes that all clusters have roughly similar sizes. In real mall data, this is rarely true—there may be a very small groups of luxury shoppers and a very large group of casual visitors. As a result, smaller but strategically important segments can be swallowed by larger clusters and go unnoticed.
- Evaluating Cluster Quality: The Elbow Method is subjective, so analysts often complement it with quantitative metrics such as the Silhouette Score or Davies–Bouldin Index. These metrics help assess how well-separated and cohesive the clusters are, providing a more objective validation of the chosen number of clusters.
- Business Constraint Awareness: Not all statistically valid clusters are business-useful. A cluster with only marginal differences in spending behavior may not justify a separate marketing strategy. Data scientists must collaborate with business teams to ensure clusters translate into real operational actions.
- Choosing the Right Distance Metric (When Possible): While standard K-Means is locked into Euclidean distance, it’s important to recognize that Euclidean distance assumes spherical clusters. If your customer behavior forms elongated or irregular patterns, K-Means may oversimplify reality. This is why K-Means is best used when clusters are roughly compact and well-separated.
- If your mall data starts including 20+ variables (age, visit frequency, dwell time, parking usage, etc.), the concept of "distance" starts to break down. In high-dimensional space, all points begin to look equally far apart. To keep your clusters meaningful, it’s common to use PCA (Principal Component Analysis) to reduce the number of features before running K-Means.
- The algorithm works through an iterative process: Assignment (assigning customers to the nearest centroid) and Update (moving the centroid to the mean of its assigned points). The model "converges" when the centroids stop moving significantly. If your mall data is highly volatile, you might need to increase the max_iter parameter to ensure the model actually finishes its journey.
- Because K-Means can be a bit finicky with initializations, data scientists often use Stability Analysis. By running the model on different subsets of your mall data, you can see if the same clusters consistently emerge. If a "High Spender" group only appears half the time, it’s likely a ghost in the data rather than a reliable business segment.
- K-Means relies on Euclidean distance, which is extremely sensitive to the scale of your data. If your "Annual Income" is in the thousands but your "Spending Score" is 1–100, the algorithm will treat incomes as the dominant factor simply because the numbers are larger. You must apply Standardization (Z-score normalization) so that $1,000 in income doesn't outweigh a 10-point shift in spending behavior.
- Strategic Segment Profiling: Once the algorithm converges, you can visualize the results on a scatter plot to identify distinct behavioral archetypes—such as High Earners/High Spenders or Low Earners/Low Spenders—allowing the mall management to create highly personalized marketing campaigns for each unique group.
- K-Means++ Initialization: Standard K-Means used to pick initial "centroids" randomly, which often led to poor convergence. K-Means++ is the modern standard; it selects the first centroid randomly but picks subsequent ones based on their distance from existing centroids, ensuring they are spread out from the start.
- While the Elbow Method is great for WCSS, the Silhouette Score is the "sanity check" for cluster quality. It measures how similar an object is to its own cluster compared to other clusters. A high Silhouette Score means your mall segments are well-defined and distinct, whereas a low score suggests your clusters are overlapping and messy.
- Impact of Categorical Data: Standard K-Means is designed for continuous numerical data (like $\$$ or scores). If your mall data includes categorical info like "Gender" or "Membership Type," you shouldn't use Euclidean distance. Instead, you would look into K-Prototypes or convert categories into numerical representations carefully to avoid biasing the distance.
- The Problem of Hard Assignment: K-Means is a "Hard Clustering" algorithm—every customers must belong to exactly one group. In reality, a customer might sit right on the border between "Budget Conscious" and "Average Spender." For those cases, "Soft Clustering" methods (like Gaussian Mixture Models) are used, but K-Means remains the preferred choice for clear-cut business action.
- Creating an unsupervised learning model using the K-Means Clustering technique. Data on visitors from a mall.
- Non-Global Optima: K-Means is a "greedy" algorithm. This means it can sometimes get stuck in a local minimum rather than finding the best overall (global) solution. Running the algorithm multiple times with different initializations (the n_init parameter in many libraries) helps ensure you find the most stable configuration.
- The "Curse of Dimensionality": As you add more features (Age, Income, Visit Frequency, Tenures, etc.), the "distance" between any two points starts to become uniform. In high-dimensional space, everything looks far away from everything else, making clusters less meaningful. Stick to the most impactful features.
- The Assumption of Spherical Clusters: K-Means naturally tries to create "round" clusters. Hence, If your customer segments are elongated, elliptical, or irregularly shaped, K-Means might struggle. It essentially assumes that the variance of each cluster is equal and the features are independent.
- Feature Scaling is Mandatory: Since K-Means relies on Euclidean distance, features with larger scales will dominate the calculation. If "Annual Income" is in the thousands and "Spending Score" is 1-100, the model will essentially ignore the score. Always apply StandardScaler or MinMaxScaler before fitting.
- The Silhouette Coefficient: While the Elbow Method measures compactness (WCSS), the Silhouette Score measures how well-separated the clusters are. A score near $+1$ means the customer is far from neighboring clusters, while a score near $0$ suggests they are on the boundary.
- K-Means is a Hard Clustering algorithm, meaning every customer belongs to exactly one group. In reality, a customer might be 55% "Budget Shopper" and 45% "Luxury Seeker." This lack of "membership probability" (which models like Gaussian Mixture Models provide) can lead to missed opportunities for customers who sit right on the border of two segments.
- The Silhouette Coefficient: While the Elbow Method is the go-to, the Silhouette Score is a more refined metric. It measures how similar a point is to its own cluster compared to other clusters. A score near $+1$ indicates that the customer is well-matched to their group and poorly matched to neighboring ones.
- Handling High-Dimensional Data: While mall data often focuses on "Income" and "Spending Score," adding more features (like age, frequency of visits, or dwell time) can lead to the "Curse of Dimensionality." In high-dimensional spaces, the distance between any two points becomes nearly constant, making it harder for K-Means to find meaningful clusters.
- Optimal Cluster Selection: Before running the model, you must determine the ideal number of groups ($k$) using the Elbow Method. By plotting the Within-Cluster Sum of Squares (WCSS) against various values of $k$, you identify the "elbow" point where adding more clusters no longer significantly improves also the model's tightness.
- Centroid Initialization and Iteration: The algorithm begins by placing $k$ random centroids in the data space and assigning each customer to the nearest one. It then iteratively recalculates the center of each group and reassigns points until the clusters become stable and the total variance is minimized.
- The Convergence Criterion: The iterative process doesn't go on forever. It stops when the centroids no longer change position significantly or when a pre-defined maximum number of iterations is reached, signaling that the model has found the most stable configuration.
- Minimizing the Objective Function: Mathematically, the goal of the algorithm is to minimize the Inertia, also known as the Within-Cluster Sum of Squares (WCSS). 
- Sensitivity to Outliers: K-Means is particularly sensitive to outliers because they can significantly pull the centroids away from the true center of the main cluster. Pre-processing the mall data to handle extreme "big spenders" or "rare earners" is crucial for balanced groups.
- The K-Means++ Initialization: To avoid the "random initialization trap"—where poor starting points lead to suboptimal clusters—most modern implementations use K-Means++. This smart initialization spreads the initial centroids far apart from each other to ensure a more reliable result.
- Feature Scaling Necessity: Since K-Means relies on Euclidean distance, features with larger scales can dominate the result. You must apply Standardization or Normalization to ensure that "Annual Income" and "Spending Score" contribute equally to the distance calculations.
- Strategic Segment Profiling: Once the algorithm converges, you can visualize the results on a scatter plot to identify distinct behavioral archetypes. This allows mall management to distinguish between groups like High Earners/High Spenders and Low Earners/Low Spenders, facilitating highly personalized marketing campaigns.
- Distance-Based Logic: The model relies on calculating the Euclidean distance between data points to ensure that customers within a group are as similar as possible. Because this math is sensitive to scale, it is crucial to normalize your data (like income and age) so that one feature doesn't disproportionately influence the groupings.
- Actionable Business Insights: Beyond simple grouping, K-means provides the "coordinates" of your average customer in each segment to help predict future behavior. These insights enable precision targeting, such as offering luxury rewards to top-tier spenders while sending discount coupons to price-sensitive clusters.
- K-Means naturally tries to create spherical (circular) clusters of similar sizes. If your mall data actually has elongated or "U-shaped" distributions (e.g., a group of shoppers that bridges two different spending tiers), K-Means will struggle. It will try to "cut" those shapes into circles, which might misrepresent the actual flow of your customer base.
```
import pandas as pd
```

## ⛄🌀⭐ Convert to Data Frame ⭐🌀⛄
Convert csv file to dataframe.
```
df = pd.read_csv('Mall_Customers.csv')
```

## ⛄🌀⭐ Show Head Function ⭐🌀⛄
Show the first 3 lines.
```
df.head(3)
```

## ⛄🌀⭐ Final Appearance ⭐🌀⛄
The appearance of the first 3 rows of the dataframe above is as follows.
![image](https://github.com/diantyapitaloka/Kmeans-Clustering/assets/147487436/510ce9fb-d8fb-43de-bc25-d90e7d1adfad)

## ⛄🌀⭐ Preporcessing Data ⭐🌀⛄
Then we will do a little preprocessing, namely changing the column names to make them more uniform. Then the gender column is a categorical column, so we will convert the data into numerical data.

Change column name.
```
df = df.rename(columns={'Gender': 'gender', 'Age': 'age',
'Annual Income (k$)': 'annual_income',
'Spending Score (1-100)': 'spending_score'})
```
 
Convert categorical data to numeric data.
```
df['gender'].replace(['Female', 'Male'], [0,1], inplace=True)
```
 
Display data that has been preprocessed.
```
df.head(3)
```

After preprocessing by changing the column names to make them more uniform, the results are as below.
![image](https://github.com/diantyapitaloka/Kmeans-Clustering/assets/147487436/7b5791e0-9fc0-45be-b529-0e8a051fcb34)

## ⛄🌀⭐ Import KMeans ⭐🌀⛄
In the next stage we will import K-Means. At this stage we will also remove the Customer ID and gender columns because they are less relevant for the clustering process. Next, we will determine the optimal K value using the Elbow method. The K-means library from SKLearn provides a function to calculate the inertia of K-Means with a certain number of K. Here we will create a list containing the inertia of K values between 1 and 11.

```
from sklearn.cluster import KMeans
```

## ⛄🌀⭐ Remove Useless Data ⭐🌀⛄
Remove customer ID and gender columns.
```
X = df.drop(['CustomerID', 'gender'], axis=1)
```

## ⛄🌀⭐ Creating a List ⭐🌀⛄
Create a list containing inertia.
```
clusters = []
for i in range(1,11):
km = KMeans(n_clusters=i).fit(X)
clusters.append(km.inertia_)
```

## ⛄🌀⭐ Inertia Plot ⭐🌀⛄
Run the code below to create an inertia plot for each K value. According to the plot below, we can see that the elbow is at a K value equal to 5, where the decrease in inertia is no longer significant after the K value equals 5. Don't forget to import the library needed to create a plot.

```
import matplotlib.pyplot as plt
%matplotlib inline
import seaborn as sns
```

## ⛄🌀⭐ Create an Inertia Plot ⭐🌀⛄
Create an inertia plot
```
fig, ax = plt.subplots(figsize=(8, 4))
sns.lineplot(x=list(range(1, 11)), y=clusters, ax=ax)
ax.set_title('Search Elbow')
ax.set_xlabel('Clusters')
ax.set_ylabel('Inertia')
```

The results of the code above display an inertia plot as follows.
![image](https://github.com/diantyapitaloka/Kmeans-Clustering/assets/147487436/b3e48bfb-9f25-49a7-bd02-21f8f597a839)

## ⛄🌀⭐ Elbow Method ⭐🌀⛄
Finally, we can retrain K-Means with the number of K obtained from the Elbow method. Then we can plot the K-Means clustering results by running the code below.

Create a KMeans object
```
km5 = KMeans(n_clusters=5).fit(X)
```
 
Add a label column to the dataset
```
X['Labels'] = km5.labels_
```

## ⛄🌀⭐ Create KMeans Plot ⭐🌀⛄
Create a KMeans plot with 5 clusters
```
plt.figure(figsize=(8,4))
sns.scatterplot(x=X['annual_income'], y=X['spending_score']
hue=X['Labels'],
palette=sns.color_palette('hls', 5))
plt.title('KMeans with 5 Clusters')
plt.show()
```

## ⛄🌀⭐ Output ⭐🌀⛄
So if the code above is executed, the KMeans display with 5 clusters will look like the one below.
The Output is :
![image](https://github.com/diantyapitaloka/Kmeans-Clustering/assets/147487436/6bf9a724-dc93-47d8-aecb-f3219f455ef1)


## ⛄🌀⭐ License ⭐🌀⛄
- Copyright by Diantya Pitaloka

  
