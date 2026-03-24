import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, adjusted_rand_score, silhouette_score
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer


def load_data():
    url = "https://raw.githubusercontent.com/susanli2016/PyCon-Canada-2019-NLP-Tutorial/master/bbc-text.csv"
    
    try:
        df = pd.read_csv(url)
    except Exception as e:
        print(f"Failed to load data from {url}: {e}")
        raise

    texts = df["text"].tolist()
    labels = df["category"].tolist()
    
    # Converting text categories to integer labels for modeling
    encoder = LabelEncoder()
    encoded_labels = encoder.fit_transform(labels)
    
    return texts, encoded_labels, encoder.classes_


def generate_features(X_train_text, X_test_text):
    representations = {}
    
    # 1. Bag of Words (BoW)
    bow_vectorizer = CountVectorizer(max_features=5000, stop_words='english')
    representations["BoW"] = (
        bow_vectorizer.fit_transform(X_train_text),
        bow_vectorizer.transform(X_test_text)
    )
    
    # 2. TF-IDF
    tfidf_vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    representations["TF-IDF"] = (
        tfidf_vectorizer.fit_transform(X_train_text),
        tfidf_vectorizer.transform(X_test_text)
    )
    
    # 3. Sentence Transformers
    st_model = SentenceTransformer('all-MiniLM-L6-v2')
    representations["Embeddings"] = (
        st_model.encode(X_train_text, batch_size=32, show_progress_bar=True),
        st_model.encode(X_test_text, batch_size=32, show_progress_bar=False)
    )
    
    return representations, bow_vectorizer, tfidf_vectorizer, st_model


def run_classification(representations, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(kernel='linear', random_state=42)
    }
    
    results = []
    
    print("\n--- Running Supervised Classification ---")
    
    for rep_name, (X_train, X_test) in representations.items():
        print(f"\nEvaluating features: {rep_name}")
        
        for model_name, model in models.items():
            start_time = time.time()
            model.fit(X_train, y_train)
            train_time = time.time() - start_time
            
            predictions = model.predict(X_test)
            acc = accuracy_score(y_test, predictions)
            f1 = f1_score(y_test, predictions, average='weighted')
            
            print(f"  -> {model_name:<20} | Acc: {acc:.3f} | F1: {f1:.3f} | Fit Time: {train_time:.2f}s")
            results.append([rep_name, model_name, acc, f1, train_time])
            
    df_results = pd.DataFrame(results, columns=["Representation", "Model", "Accuracy", "F1", "TrainTime"])
    df_results.to_csv("classification_results.csv", index=False)
    
    pivot_acc = df_results.pivot(index='Model', columns='Representation', values='Accuracy')
    ax = pivot_acc.plot(kind='bar', figsize=(8, 6))
    
    plt.title("Classification Accuracy Comparison", pad=15)
    plt.ylabel("Accuracy Score")
    plt.xlabel("Classifier Model")
    plt.xticks(rotation=0)
    plt.legend(title="Text Feature")
    plt.tight_layout()
    plt.savefig("classification_plot.png", dpi=150)
    plt.close()


def run_clustering(texts, true_labels, bow_vec, tfidf_vec, st_model):
    print("\n--- Running Unsupervised Clustering ---")
    
    
    cluster_features = {
        "BoW": bow_vec.fit_transform(texts),
        "TF-IDF": tfidf_vec.fit_transform(texts),
        "Embeddings": st_model.encode(texts, batch_size=32, show_progress_bar=True)
    }
    
    results = []
    num_clusters = len(np.unique(true_labels))
    
    for name, X in cluster_features.items():
        start_time = time.time()
        
        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
        predictions = kmeans.fit_predict(X)
        
        duration = time.time() - start_time
        
        # cluster metrics
        sil_score = silhouette_score(X, predictions)
        ari_score = adjusted_rand_score(true_labels, predictions)
        
        print(f"\n{name} Results:")
        print(f"  -> Silhouette Score: {sil_score:.3f}")
        print(f"  -> Adjusted Rand Index (ARI): {ari_score:.3f}")
        print(f"  -> Processing Time: {duration:.2f}s")
        
        results.append([name, sil_score, ari_score, duration])
        
    df_cluster = pd.DataFrame(results, columns=["Representation", "Silhouette", "ARI", "Time"])
    df_cluster.to_csv("clustering_results.csv", index=False)
    
    x_pos = np.arange(len(df_cluster))
    bar_width = 0.35
    
    plt.figure(figsize=(8, 6))
    plt.bar(x_pos - bar_width/2, df_cluster["Silhouette"], width=bar_width, label="Silhouette (Cohesion)")
    plt.bar(x_pos + bar_width/2, df_cluster["ARI"], width=bar_width, label="ARI (Label Match)")
    
    plt.xticks(x_pos, df_cluster["Representation"])
    plt.title("Clustering Quality by Representation Type", pad=15)
    plt.ylabel("Metric Score")
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig("clustering_plot.png", dpi=150)
    plt.close()


def main():
    texts, labels, classes = load_data()
    print(f"Successfully loaded dataset with {len(texts)} articles across {len(classes)} categories.")
    print(f"Categories found: {', '.join(classes)}")
    
    print("\nSplitting data into train/test sets (80/20 split)...")
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    representations, bow_vec, tfidf_vec, st_model = generate_features(X_train_text, X_test_text)
    
    run_classification(representations, y_train, y_test)
    
    run_clustering(texts, labels, bow_vec, tfidf_vec, st_model)
    


if __name__ == "__main__":
    main()
