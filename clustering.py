import numpy as np
import os
import re
import warnings
warnings.filterwarnings('ignore')

from collections import Counter
from sklearn.cluster import KMeans, DBSCAN
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from config import EMBEDDINGS_PATH, KMEANS_CLUSTERS, ST_MODEL_NAME


def get_embeddings(texts, cache_path=None):
    if cache_path is None:
        cache_path = EMBEDDINGS_PATH

    if os.path.exists(cache_path):
        print("Загрузка эмбеддингов из кеша...")
        return np.load(cache_path)

    print(f"Вычисление эмбеддингов ({len(texts)} текстов)...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(ST_MODEL_NAME)
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
    embeddings = np.array(embeddings)

    np.save(cache_path, embeddings)
    print(f"Эмбеддинги сохранены: {cache_path}")
    return embeddings


def perform_clustering(embeddings, texts, sentiments, n_clusters=None):
    if n_clusters is None:
        n_clusters = KMEANS_CLUSTERS

    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)

    print(f"KMeans с {n_clusters} кластерами...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans_labels = kmeans.fit_predict(embeddings_scaled)

    print("DBSCAN...")
    dbscan = DBSCAN(eps=0.8, min_samples=5)
    dbscan_labels = dbscan.fit_predict(embeddings_scaled)

    print("t-SNE визуализация...")
    max_samples = 3000
    if len(embeddings) > max_samples:
        np.random.seed(42)
        indices = np.random.choice(len(embeddings), max_samples, replace=False)
        indices = np.sort(indices)
    else:
        indices = np.arange(len(embeddings))

    perplexity = min(30, len(indices) - 1)
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
    tsne_coords = tsne.fit_transform(embeddings_scaled[indices])

    cluster_info_kmeans = _get_cluster_info(
        kmeans_labels[indices], texts[indices] if isinstance(texts, np.ndarray) else [texts[i] for i in indices],
        sentiments[indices] if isinstance(sentiments, np.ndarray) else [sentiments[i] for i in indices]
    )

    cluster_info_dbscan = _get_cluster_info(
        dbscan_labels[indices], texts[indices] if isinstance(texts, np.ndarray) else [texts[i] for i in indices],
        sentiments[indices] if isinstance(sentiments, np.ndarray) else [sentiments[i] for i in indices]
    )

    return {
        'kmeans_labels': kmeans_labels[indices].tolist(),
        'dbscan_labels': dbscan_labels[indices].tolist(),
        'tsne_coords': tsne_coords.tolist(),
        'cluster_info_kmeans': cluster_info_kmeans,
        'cluster_info_dbscan': cluster_info_dbscan,
        'indices': indices.tolist(),
        'texts': [texts[i] if isinstance(texts, np.ndarray) else texts[i] for i in indices],
        'sentiments': [float(sentiments[i]) if isinstance(sentiments, np.ndarray) else float(sentiments[i]) for i in indices],
    }


def _get_cluster_info(labels, texts, sentiments):
    """Извлечь информацию о каждом кластере."""
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'is', 'it', 'was', 'are', 'were', 'be', 'been',
        'has', 'have', 'had', 'do', 'does', 'did', 'not', 'no', 'this', 'that',
        'i', 'me', 'my', 'you', 'your', 'we', 'our', 'they', 'them', 'their',
        'he', 'she', 'his', 'her', 'its', 'what', 'which', 'who', 'whom',
        'so', 'if', 'than', 'too', 'very', 'can', 'will', 'just', 'don',
        'should', 'now', 'from', 'as', 'would', 'could', 'about', 'up',
        'out', 'all', 'there', 'when', 'one', 'more', 'also', 'after',
        'how', 'get', 'got', 'am', 't', 's',
    }

    unique_labels = sorted(set(labels))
    cluster_info = []

    for label in unique_labels:
        mask = np.array(labels) == label
        cluster_texts = [t for t, m in zip(texts, mask) if m]
        cluster_sentiments = [s for s, m in zip(sentiments, mask) if m]

        all_words = []
        for text in cluster_texts:
            words = re.findall(r'[a-zA-Z]+', str(text).lower())
            words = [w for w in words if len(w) > 2 and w not in stop_words]
            all_words.extend(words)
        top_words = Counter(all_words).most_common(10)

        valid_sentiments = [s for s in cluster_sentiments if s in (0, 1, 0.0, 1.0)]
        positive_ratio = np.mean(valid_sentiments) if valid_sentiments else 0.0

        examples = cluster_texts[:5]

        cluster_info.append({
            'label': int(label),
            'size': int(sum(mask)),
            'top_words': [(w, int(c)) for w, c in top_words],
            'positive_ratio': round(float(positive_ratio), 3),
            'examples': [str(e)[:200] for e in examples],
        })

    return cluster_info


if __name__ == '__main__':
    from data_loader import load_csv_data
    df = load_csv_data()

    texts = df['text'].values
    sentiments = df['sentiment'].fillna(-1).values

    embeddings = get_embeddings(list(texts))
    result = perform_clustering(embeddings, texts, sentiments)

    print("\nKMeans кластеры:")
    for info in result['cluster_info_kmeans']:
        print(f"  Кластер {info['label']}: {info['size']} отзывов, "
              f"позитив={info['positive_ratio']:.1%}, "
              f"слова: {[w for w, _ in info['top_words'][:5]]}")
