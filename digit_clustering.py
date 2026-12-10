"""Handwritten digit recognition with K-means clustering.

Started as a Codecademy guided project ("Handwriting Recognition").
K-means groups the 1,797 scikit-learn digit images into 10 clusters without
ever seeing the labels. I then check how well those clusters line up with the
real digits, and use them to read four digits I drew myself.

Run:  python digit_clustering.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write figures to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, confusion_matrix
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC

FIGURES = Path(__file__).parent / "figures"
FIGURES.mkdir(exist_ok=True)

digits = datasets.load_digits()
# 64 values per image, one per pixel of an 8x8 grid: 0 is white, 16 is black
print(digits.data.shape, "images, labels 0-9")

# Look at 64 sample images with their labels
fig = plt.figure(figsize=(6, 6))
fig.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=0.05, wspace=0.05)
for i in range(64):
    ax = fig.add_subplot(8, 8, i + 1, xticks=[], yticks=[])
    ax.imshow(digits.images[i], cmap=plt.cm.binary, interpolation="nearest")
    ax.text(0, 7, str(digits.target[i]))
fig.savefig(FIGURES / "sample_digits.png", dpi=120)

# K-means: k = 10 because there are 10 digits.
# n_init=10 runs K-means from 10 starting points and keeps the best,
# so the clusters don't change from run to run or between library versions.
model = KMeans(n_clusters=10, random_state=42, n_init=10)
clusters = model.fit_predict(digits.data)

# Name each cluster after the digit most of its images really are.
# The course hard-coded this mapping by eye from the centroid pictures,
# which silently breaks whenever the cluster numbering changes.
cluster_to_digit = {
    c: int(np.bincount(digits.target[clusters == c]).argmax()) for c in range(10)
}
predicted = np.array([cluster_to_digit[c] for c in clusters])
accuracy = (predicted == digits.target).mean()
print("Cluster -> digit:", dict(sorted(cluster_to_digit.items())))
print(f"Images whose cluster matches their real digit: {accuracy:.1%}")
print(f"Adjusted Rand index (1 = perfect, 0 = random): {adjusted_rand_score(digits.target, clusters):.3f}")

per_digit = {d: (predicted[digits.target == d] == d).mean() for d in range(10)}
print("Per-digit match:", {d: f"{v:.0%}" for d, v in per_digit.items()})
missing = sorted(set(range(10)) - set(cluster_to_digit.values()))
if missing:
    print("Digits with no cluster of their own:", missing)

# Cluster centres: what K-means thinks each digit looks like
fig = plt.figure(figsize=(8, 3.4))
fig.suptitle("Cluster centres, labelled with the digit most of their images are")
for i in range(10):
    ax = fig.add_subplot(2, 5, 1 + i, xticks=[], yticks=[])
    ax.imshow(model.cluster_centers_[i].reshape((8, 8)), cmap=plt.cm.binary)
    ax.set_title(str(cluster_to_digit[i]))
fig.tight_layout()
fig.savefig(FIGURES / "cluster_centres.png", dpi=150)

# Where clusters confuse digits
cm = confusion_matrix(digits.target, predicted, labels=range(10))
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xlabel("Digit from cluster"); ax.set_ylabel("Real digit")
for (r, c), v in np.ndenumerate(cm):
    if v:
        ax.text(c, r, v, ha="center", va="center", fontsize=7, color="white" if v > cm.max() / 2 else "black")
ax.set_title(f"K-means vs real digits ({accuracy:.0%} match)")
fig.tight_layout()
fig.savefig(FIGURES / "confusion_matrix.png", dpi=150)

# Testing: four digits I drew in the Codecademy drawing pad (8x8, values 0-7.6)
new_samples = np.array([
[0.00,0.00,0.92,2.29,1.37,0.00,0.00,0.00,0.00,0.84,7.17,7.62,7.17,0.00,0.00,0.00,0.00,1.53,7.62,5.19,7.62,1.45,0.00,0.00,0.00,0.54,4.42,4.42,7.62,1.37,0.00,0.00,0.00,0.54,4.04,7.55,5.41,0.08,0.00,0.00,0.00,5.64,7.62,7.62,7.62,7.63,2.59,0.00,0.00,1.98,3.05,3.05,3.05,3.05,0.76,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00],
[0.00,0.00,0.00,0.00,0.38,0.30,0.00,0.00,0.00,0.00,0.00,0.92,6.86,5.56,0.00,0.00,0.00,0.00,0.00,4.04,7.62,6.56,0.00,0.00,0.00,0.00,0.00,2.29,5.72,7.62,0.00,0.00,0.00,0.00,0.00,0.00,3.05,7.62,0.00,0.00,0.00,0.00,0.00,3.36,7.24,7.62,5.65,0.00,0.00,0.00,0.00,2.29,4.57,4.57,4.12,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00],
[0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,1.14,6.10,6.86,6.79,1.37,0.00,0.00,0.00,5.49,7.24,4.65,5.26,0.92,0.00,0.00,0.15,7.09,5.72,2.29,2.21,0.31,0.00,0.00,0.76,7.62,7.62,7.62,7.62,6.33,0.23,0.00,0.61,7.63,7.63,7.62,7.62,7.55,0.61,0.00,0.00,3.05,3.81,3.81,3.81,1.91,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00],
[0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00,3.36,4.57,3.81,0.08,0.00,0.00,0.00,1.15,7.62,7.24,7.62,5.11,0.00,0.00,0.00,1.52,7.62,2.06,4.42,7.62,0.00,0.00,0.00,1.45,7.62,5.95,5.72,7.62,0.00,0.00,0.00,0.00,3.20,6.33,7.17,7.62,0.00,0.00,0.00,0.92,4.58,4.57,6.25,7.62,0.00,0.00,0.00,1.37,6.10,6.10,6.10,3.51,0.00,0.00]
]
)

new_clusters = model.predict(new_samples)
print("My handwriting reads as:", "".join(str(cluster_to_digit[c]) for c in new_clusters))

fig = plt.figure(figsize=(6, 1.9))
for i, (img, c) in enumerate(zip(new_samples, new_clusters)):
    ax = fig.add_subplot(1, 4, i + 1, xticks=[], yticks=[])
    ax.imshow(img.reshape(8, 8), cmap=plt.cm.binary)
    ax.set_title(f"read as {cluster_to_digit[c]}")
fig.tight_layout()
fig.savefig(FIGURES / "my_digits.png", dpi=150)

# Is it K-means, or my drawings? A supervised SVC, which does see the labels,
# scores ~97% on the dataset. If both models read my drawings the same way,
# how my drawings compare with the training images (stroke thickness,
# position, value range) matters more than the choice of clustering.
svc = SVC(gamma=0.001)
cv_accuracy = cross_val_score(svc, digits.data, digits.target, cv=5).mean()
svc.fit(digits.data, digits.target)
print(f"Supervised SVC, 5-fold accuracy on the dataset: {cv_accuracy:.1%}")
print("SVC reads my handwriting as:", "".join(map(str, svc.predict(new_samples))))
