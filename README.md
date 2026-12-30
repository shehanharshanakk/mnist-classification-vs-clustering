# MNIST Classification and Clustering

### A Comparative Study of Supervised Classification and Unsupervised Clustering Techniques

An experimental study of machine learning approaches for handwritten digit recognition and unsupervised pattern discovery using the MNIST dataset.

---

## Table of Contents

- [Overview](#overview)
- [Research Objectives](#research-objectives)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Classification Results](#classification-results)
- [Clustering Results](#clustering-results)
- [Visualisations](#visualisations)
- [Key Findings](#key-findings)
- [Repository Structure](#repository-structure)
- [Technical Report](#technical-report)
- [Installation and Usage](#installation-and-usage)
- [Reproducibility and Notes](#reproducibility-and-notes)
- [Authors](#authors)
- [Acknowledgements](#acknowledgements)

---

## Overview

Handwritten digit recognition is a fundamental problem in machine learning and computer vision. While supervised learning uses labelled examples to learn classification boundaries, unsupervised learning attempts to discover meaningful structures in data without using class labels during training.

This project investigates both approaches through a comparative experimental study using handwritten digit images.

The work explores a range of classification and clustering algorithms, alongside different preprocessing techniques, feature extraction methods, dimensionality reduction strategies, and model configurations.

The main emphasis is on practical implementation, quantitative evaluation, visualisation, and interpretation of experimental results.

## Research Objectives

The project aims to:

- Implement and compare different supervised classification algorithms.
- Investigate preprocessing and feature extraction techniques for handwritten digit images.
- Evaluate classification performance using accuracy and other classification metrics.
- Apply unsupervised clustering algorithms without using digit labels during model fitting.
- Compare clustering quality using internal and external evaluation measures.
- Investigate the effects of feature representation and algorithm parameters on clustering performance.
- Analyse the strengths, limitations, and differences between supervised and unsupervised approaches.

## Dataset

The experiments use a dataset containing **10,000 grayscale handwritten digit images**, representing the ten classes from 0 to 9.

| Property | Description |
|---|---|
| Number of images | 10,000 |
| Image dimensions | 28 × 28 pixels |
| Features per image | 784 |
| Number of classes | 10 |
| Pixel representation | Grayscale intensity values |

### Classification Data Split

The classification experiments use stratified sampling with a fixed random seed of 42.

| Subset | Number of images |
|---|---:|
| Training | 7,000 |
| Validation | 1,000 |
| Testing | 2,000 |
| **Total** | **10,000** |

The test set is reserved for final evaluation. The classification results presented in this README are validation results.

### Dataset Note

The experiments use the supplied `mnist_test.csv` file rather than the complete original MNIST training and testing partitions. This distinction is important when interpreting and comparing the results.

The dataset is not included in this repository.

## Methodology

The study is divided into two main experimental components.

### 1. Supervised Classification

A variety of machine learning algorithms are investigated to recognise handwritten digits.

**Algorithms**

- k-Nearest Neighbours (k-NN)
- Softmax Regression
- Gaussian Naive Bayes
- Linear Discriminant Analysis (LDA)
- Quadratic Discriminant Analysis (QDA)
- Support Vector Machines (SVM)
- Decision Trees
- Random Forest
- Gradient Boosting
- Multilayer Perceptron (MLP)
- Convolutional Neural Networks (CNN)
- Nearest Centroid

**Preprocessing and feature extraction**

- Pixel intensity normalisation
- Image deskewing and centring
- Histogram of Oriented Gradients (HOG)
- Principal Component Analysis (PCA)
- Raw image representations for CNN experiments

The experiments investigate how different feature representations and model architectures influence classification performance.

### 2. Unsupervised Clustering

Clustering algorithms are investigated to discover groupings of handwritten digits without using digit labels during model fitting.

**Algorithms**

- K-Means
- MiniBatch K-Means
- Gaussian Mixture Models (GMM)
- Agglomerative Clustering
- Density-Based Spatial Clustering of Applications with Noise (DBSCAN)

**Feature representations investigated**

- Raw pixel features
- Normalised pixel features
- PCA representations with different component counts
- Autoencoder latent representations
- HOG features
- Combined and fused feature representations

**Evaluation metrics**

External evaluation:

- Adjusted Rand Index (ARI)
- Normalised Mutual Information (NMI)
- Purity

Internal evaluation:

- Silhouette Coefficient
- Davies–Bouldin Index
- Calinski–Harabasz Index

Digit labels are used only after clustering to evaluate and interpret the discovered groups, not to fit the clustering algorithms.

## Classification Results

### Selected Validation Performance

| Classifier | Validation Accuracy |
|---|---:|
| Multilayer Perceptron (MLP) | **98.80%** |
| RBF Support Vector Machine | 98.70% |
| CNN Ensemble | 98.70% |
| Softmax Regression | 98.20% |
| Quadratic Discriminant Analysis | 98.10% |
| k-Nearest Neighbours | 97.70% |
| Gradient Boosting | 97.60% |
| Random Forest | 97.40% |
| Linear Discriminant Analysis | 97.00% |
| Gaussian Naive Bayes | 95.30% |
| Nearest Centroid | 94.10% |
| Decision Tree | 91.60% |

The MLP achieved the highest validation accuracy of **98.80%**, corresponding to 12 incorrectly classified images out of 1,000.

The RBF SVM and CNN ensemble each achieved 98.70%. The small differences between the leading models should not be interpreted as conclusive evidence of superiority.

## Clustering Results

### Best Performing Configuration

The strongest clustering result was obtained using:

- **Algorithm:** Agglomerative Clustering
- **Linkage:** Ward
- **Feature representation:** PCA-50
- **Number of clusters:** 10

### Evaluation Results

| Metric | Result |
|---|---:|
| Adjusted Rand Index (ARI) | **0.580** |
| Normalised Mutual Information (NMI) | **0.693** |
| Purity | 0.728 |
| Silhouette Coefficient | 0.056 |
| Davies–Bouldin Index | 2.802 |
| Calinski–Harabasz Index | 408.482 |

### Comparison of Leading Clustering Approaches

| Method and Representation | ARI | NMI |
|---|---:|---:|
| Agglomerative Ward + PCA-50 | **0.580** | **0.693** |
| Agglomerative Ward + PCA-95 | 0.530 | 0.678 |
| GMM Full + PCA-50 | 0.507 | 0.671 |
| GMM Full + Autoencoder-32 | 0.452 | 0.583 |
| K-Means + HOG | 0.502 | 0.621 |

The results demonstrate that feature representation and algorithm selection have a substantial influence on clustering quality.

The relatively low silhouette score also highlights that recovering the original digit classes through unsupervised clustering remains challenging, even when external agreement measures are reasonably strong.

## Visualisations

The repository contains **82 experimental visualisations**, covering classification and clustering experiments.

### Classification

The classification visualisations include confusion matrices, model comparisons, feature extraction, PCA, model behaviour, and error analysis.

![MLP Classification Results](figures/classification/mlp_results.png)

![SVM Classification Results](figures/classification/svm_final_analysis.png)

![k-NN Confusion Matrix](figures/classification/knn_confusion.png)

[View all classification visualisations](figures/classification/)

### Clustering

The clustering visualisations cover preprocessing, feature representations, dimensionality reduction, cluster evaluation, and grouping analysis.

![Clustering PCA Visualisation](figures/clustering/fig_pca2d.png)

![Clustering Contingency Matrix](figures/clustering/fig_contingency.png)

![Clustering Representatives](figures/clustering/fig_representatives.png)

[View all clustering visualisations](figures/clustering/)

## Key Findings

1. **Strong supervised performance:** The investigated classifiers achieved high validation accuracy, with the MLP reaching 98.80%.

2. **Importance of feature engineering:** Deskewing, HOG, and PCA provided useful feature representations for classical classification algorithms.

3. **Clustering is more challenging:** Unlike supervised classification, clustering must discover meaningful groupings without access to class labels during fitting.

4. **PCA-50 performed effectively:** A 50-component PCA representation provided the strongest result for the investigated Agglomerative Clustering configuration.

5. **Algorithm choice matters:** Ward linkage substantially outperformed the alternative Agglomerative Clustering linkage configurations in the reported experiments.

6. **Evaluation requires multiple metrics:** External measures such as ARI and NMI, together with internal measures such as silhouette, provide complementary perspectives on clustering quality.

## Repository Structure

```text
mnist-classification-vs-clustering/
│
├── data/                         # Dataset-related resources (not included)
│
├── figures/
│   ├── classification/           # Classification visualisations
│   └── clustering/               # Clustering visualisations
│
├── notebooks/
│   ├── MNIST_Classification_Clustering.ipynb
│   ├── MNIST_Classification.ipynb
│   └── MNIST_Clustering.ipynb
│
├── report/
│   └── MNIST_Classification_and_Clustering_Report.pdf
│
├── src/
│   ├── classification/
│   └── clustering/
│
├── demo/
├── export/
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Technical Report

The complete technical report presents the methodology, implementation, experimental results, visualisations, analysis, and conclusions.

📄 **[View the Technical Report (PDF)](report/MNIST_Classification_and_Clustering_Report.pdf)**

## Installation and Usage

### Prerequisites

- Python 3
- pip
- Jupyter Notebook or JupyterLab

### 1. Clone the repository

```bash
git clone https://github.com/shehanharshanakk/mnist-classification-vs-clustering.git

cd mnist-classification-vs-clustering
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset

Obtain the supplied `mnist_test.csv` dataset and place it in the appropriate local data directory expected by the notebooks.

The dataset is excluded from the GitHub repository.

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5. Select an experiment

The repository provides three notebooks:

- `MNIST_Classification.ipynb` — supervised classification experiments.
- `MNIST_Clustering.ipynb` — unsupervised clustering experiments.
- `MNIST_Classification_Clustering.ipynb` — combined experimental workflow.

Open the notebook corresponding to the experiment you want to explore.

## Reproducibility and Notes

- A fixed random seed of 42 is used for the classification data split.
- The classification test set is reserved for final evaluation.
- Clustering algorithms are fitted without using digit labels.
- Labels are used after clustering for external evaluation and interpretation.
- Clustering experiments use a fixed dataset subset to manage computational requirements.
- Results may vary with random initialisation, preprocessing choices, feature representations, and algorithm parameters.
- The dataset and trained model files are excluded from the repository.
- The reported classification accuracies are validation results, not final test-set results.

---

## Authors

Harshana KKS, Sandiv AADS, Dilhara MMA, Weeraman AAS, Abeyarathne PRSCK

## Acknowledgements

This project was conducted as part of the **EE5130: Artificial Intelligence and Machine Learning** mini project.
