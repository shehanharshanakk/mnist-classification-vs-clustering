\# MNIST Classification and Clustering



\## Project Overview



This project presents a comparative study of supervised classification and unsupervised clustering techniques using the MNIST handwritten digit dataset.



The objective is to investigate different machine learning algorithms, preprocessing techniques, and feature representations, and compare their performance in recognising and grouping handwritten digits.



\## Dataset



\- 10,000 grayscale handwritten digit images

\- Image dimensions: 28 × 28 pixels

\- 784 pixel features per image

\- 10 classes (digits 0–9)



Classification data split:

\- Training: 7,000 images

\- Validation: 1,000 images

\- Test: 2,000 images

\- Random seed: 42



\## Supervised Classification



Algorithms investigated:



\- k-Nearest Neighbours (k-NN)

\- Softmax Regression

\- Gaussian Naive Bayes

\- Linear and Quadratic Discriminant Analysis

\- Support Vector Machines (SVM)

\- Decision Trees

\- Random Forest

\- Gradient Boosting

\- Multilayer Perceptron (MLP)

\- Convolutional Neural Networks (CNN)



Preprocessing and feature extraction techniques include deskewing, Histogram of Oriented Gradients (HOG), and Principal Component Analysis (PCA).



\### Selected Validation Results



| Model | Validation Accuracy |

|---|---:|

| MLP | 98.80% |

| RBF SVM | 98.70% |

| CNN Ensemble | 98.70% |



\## Unsupervised Clustering



Algorithms investigated:



\- K-Means

\- MiniBatch K-Means

\- Gaussian Mixture Models

\- Agglomerative Clustering

\- DBSCAN



\### Best Clustering Result



Agglomerative Clustering with Ward linkage using 50-component PCA features:



| Metric | Result |

|---|---:|

| Adjusted Rand Index | 0.580 |

| Normalised Mutual Information | 0.693 |

| Silhouette Coefficient | 0.056 |



\## Repository Structure



```text

mnist-classification-vs-clustering/

├── data/

├── demo/

├── export/

├── figures/

├── notebooks/

├── report/

├── src/

│   ├── classification/

│   └── clustering/

├── .gitignore

├── README.md

└── requirements.txt

```



\## Installation



Install the required packages:



```bash

pip install -r requirements.txt

```



\## Running the Experiments



The main experimental workflow is documented in:



`notebooks/MNIST\_Classification\_Clustering.ipynb`



\## Notes



\- The dataset itself is not included in this repository.

\- Classification results shown above are validation results, not final test-set results.

\- Clustering labels are used for evaluation and interpretation, not for fitting the clustering algorithms.



\## Authors



\[Add author names and affiliations here.]

