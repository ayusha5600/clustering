from sklearn.cluster import KMeans, AgglomerativeClustering
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

# Load dataset
data = pd.read_csv(r"C:\Users\Administrator\Documents\semister 4\Artificial inteligence\clustering\dataset_002.csv")

X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y)

# Standardize
scaler = StandardScaler()
X = scaler.fit_transform(X)

# PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

unique_labels = np.unique(y)
nlabels = len(unique_labels)

cmap = plt.get_cmap("rainbow")

# -----------------------------
# 1. TRUE LABELS (PCA)
# -----------------------------
plt.figure(1)
colors = cmap(np.linspace(0, 1, nlabels))
for i, l in enumerate(unique_labels):
    idxs = np.where(y == l)[0]
    plt.scatter(X_pca[idxs, 0], X_pca[idxs, 1], c=[colors[i]], label=f"Class {l}")
plt.legend()
plt.title("PCA - True Classes")

# -----------------------------
# 2. KMEANS (CORRECT K)
# -----------------------------
kmeans = KMeans(n_clusters=nlabels, random_state=42)
clusters = kmeans.fit_predict(X)

plt.figure(2)
colors = cmap(np.linspace(0, 1, nlabels))
for i, c in enumerate(clusters):
    plt.scatter(X_pca[i, 0], X_pca[i, 1], c=[colors[c]])
plt.title(f"KMeans (k={nlabels})")

# -----------------------------
# 3. KMEANS (HIGHER K)
# -----------------------------
k2 = nlabels + 3
kmeans = KMeans(n_clusters=k2, random_state=42)
clusters = kmeans.fit_predict(X)

plt.figure(3)
colors = cmap(np.linspace(0, 1, k2))
for i, c in enumerate(clusters):
    plt.scatter(X_pca[i, 0], X_pca[i, 1], c=[colors[c]])
plt.title(f"KMeans (k={k2})")

# -----------------------------
# 4. AGGLOMERATIVE (BEST)
# -----------------------------
agg = AgglomerativeClustering(n_clusters=nlabels, linkage='complete')
clusters = agg.fit_predict(X)

plt.figure(4)
colors = cmap(np.linspace(0, 1, nlabels))
for i, c in enumerate(clusters):
    plt.scatter(X_pca[i, 0], X_pca[i, 1], c=[colors[c]])
plt.title("Agglomerative (complete)")

plt.show()