# Handwritten Digit Clustering with K-means

Can K-means sort 1,797 images of handwritten digits into 10 groups without
ever seeing a label? And how close do those groups come to the real digits?

> **Codecademy guided project** ("Handwriting Recognition"). I built the first
> version during the course. Later I added a way to score the clusters, removed
> a hard-coded mapping that broke between runs, and compared against a
> supervised model.

## Results

The images are scikit-learn's built-in digits: 8×8 pixels, values 0 to 16.
K-means uses `k = 10` and `n_init = 10`, with a fixed seed.

To score the clusters, I name each one after the digit most of its images really are.

| Measure | Score |
|---|---:|
| Images whose cluster matches their real digit | **79.4%** |
| Adjusted Rand index (1 = perfect, 0 = random) | 0.667 |
| Supervised SVC, 5-fold accuracy, for comparison | 97.2% |

![Cluster centres](figures/cluster_centres.png)

Per digit, K-means does well on 0 (99%), 6 (98%) and 7 (95%). It struggles
with 1 (30%) and 8 (59%). One cluster holds 102 eights and 99 ones, so it gets
the label 8 by a hair and most 1s are counted wrong. Another 48 eights land in
the 9 cluster.

![K-means vs real digits](figures/confusion_matrix.png)

### My own handwriting

I drew four digits in Codecademy's drawing pad. K-means reads them as **8144**.
A supervised SVC reads them the same way. When two very different models agree,
that says more about how my drawings compare with the training images than
about the clustering. My drawings use pixel values from 0 to 7.6, while the
training images go up to 16; rescaling them alone doesn't change K-means'
answer.

![My digits](figures/my_digits.png)

## What I changed after the course

- **Cluster-to-digit mapping.** The course had me write it by hand, by eye,
  from the centroid pictures. That silently breaks whenever the cluster
  numbering changes, for example across library versions. It's now computed
  from the data.
- **Scoring.** Added the match rate, adjusted Rand index, per-digit scores and
  the confusion matrix, so the result is a number, not a picture.
- **Comparison.** Added the supervised SVC to separate "K-means is weak" from
  "my drawings are unusual".
- **Repeatable runs.** `n_init=10` makes the clusters stable, and figures are
  saved to `figures/`.

## Run it

```bash
pip install -r requirements.txt
python digit_clustering.py
```

The data ships with scikit-learn (`sklearn.datasets.load_digits`), so there's
nothing to download.

## What I'd do next

- Cluster in a lower-dimensional space, such as PCA or UMAP, where digit
  shapes separate better.
- Rescale and center my own drawings the same way the training images were
  prepared before predicting.
