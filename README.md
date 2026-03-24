# Text Representation Comparison: BoW vs TF-IDF vs LLM Embeddings

## Overview

This project evaluates three widely used text representation techniques:

* Bag-of-Words (BoW)
* TF-IDF
* LLM Embeddings (Sentence Transformers)

The goal was to test whether modern embedding-based approaches always outperform traditional methods, or if simpler techniques still remain competitive depending on the task.

---

## Dataset

* BBC News Dataset
* 2225 documents
* 5 categories: business, entertainment, politics, sport, tech

---

## Experiment Setup

### Vectorization Methods

* BoW → CountVectorizer
* TF-IDF → TfidfVectorizer
* Embeddings → all-MiniLM-L6-v2 (Sentence Transformers)

### Models Used

* Logistic Regression
* Support Vector Machine (SVM - linear kernel)
* Random Forest

### Tasks

* Text Classification
* Document Clustering (KMeans, k=5)

### Metrics

* Classification → Accuracy, F1-score
* Clustering → Silhouette Score, Adjusted Rand Index (ARI)

---

## Classification Results

| Representation | Model               | Accuracy | F1 Score | Train Time (s) |
| -------------- | ------------------- | -------- | -------- | -------------- |
| BoW            | Logistic Regression | 0.9798   | 0.9797   | 0.29           |
| BoW            | Random Forest       | 0.9820   | 0.9820   | 1.59           |
| BoW            | SVM                 | 0.9843   | 0.9842   | 1.85           |
| TF-IDF         | Logistic Regression | 0.9843   | 0.9842   | 0.31           |
| TF-IDF         | Random Forest       | 0.9708   | 0.9706   | 1.63           |
| TF-IDF         | SVM                 | 0.9865   | 0.9865   | 2.87           |
| Embeddings     | Logistic Regression | 0.9820   | 0.9820   | 0.24           |
| Embeddings     | Random Forest       | 0.9640   | 0.9639   | 2.71           |
| Embeddings     | SVM                 | 0.9798   | 0.9797   | 0.12           |

### Key Observations

* TF-IDF + SVM achieved the highest accuracy (0.9865)
* TF-IDF + Logistic Regression provided strong performance with low training time
* Embeddings were fastest with SVM but did not outperform TF-IDF

---

## Clustering Results

| Representation | Silhouette Score | ARI    | Time (s) |
| -------------- | ---------------- | ------ | -------- |
| BoW            | 0.1243           | 0.1020 | 2.95     |
| TF-IDF         | 0.0157           | 0.6985 | 0.56     |
| Embeddings     | 0.0663           | 0.8991 | 0.42     |

### Key Observations

* LLM Embeddings achieved the highest ARI (0.8991)
* Embeddings captured semantic similarity better for clustering
* TF-IDF performed moderately well, while BoW struggled

---

## Key Insights

1. Traditional methods like TF-IDF remain highly effective for classification tasks with clear word patterns.
2. LLM embeddings excel in capturing semantic relationships, making them better suited for clustering.
3. More complex models do not always guarantee better performance.
4. Choosing the right representation depends on the problem and dataset characteristics.

---

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

---

## Outputs

* classification_results.csv
* clustering_results.csv
* classification_plot.png
* clustering_plot.png

---

## Use Cases

* News categorization systems
* Spam detection
* Customer feedback analysis
* Document clustering and topic discovery
* Search and recommendation systems

---

## Conclusion

This project demonstrates that simpler techniques like TF-IDF can outperform more advanced approaches in structured datasets, while embeddings provide clear advantages in semantic understanding tasks.

The main takeaway is to benchmark different approaches before choosing a solution, rather than relying on assumptions about model complexity.

---

## Author

Rizwan Ahmad Khan Pathan
