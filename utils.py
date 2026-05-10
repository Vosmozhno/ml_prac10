"""
Утилиты: маскировка данных, предсказание тональности, аналитические функции.
"""
import re
import numpy as np
from collections import Counter


def mask_phone(phone):
    """Маскировка телефонного номера: +7900***1234."""
    if len(phone) >= 10:
        return phone[:4] + "***" + phone[-4:]
    return phone


def mask_name(name):
    """Маскировка имени: Jo**ne."""
    if not name or len(name) <= 3:
        return name[0] + "*" * (len(name) - 1) if name else ""
    return name[:2] + "*" * (len(name) - 4) + name[-2:]


def predict_sentiment(text, model, vectorizer):
    """
    Предсказать тональность отзыва.

    Returns:
        tuple: (label, confidence)
            - label: 'позитивный' или 'негативный'
            - confidence: float от 0 до 1
    """
    X_new = vectorizer.transform([text])
    pred = model.predict(X_new)[0]
    pred_int = int(pred)
    proba = model.predict_proba(X_new)[0]
    confidence = float(proba[pred_int])
    label = "позитивный" if pred_int == 1 else "негативный"
    return label, confidence


def top_products_by_positivity(df, n=10):
    """
    Топ товаров по доле позитивных отзывов.

    Args:
        df: DataFrame с колонками 'product' и 'sentiment'
        n: количество товаров

    Returns:
        DataFrame с колонками: product, total_reviews, positive_pct
    """
    df_binary = df[df['sentiment'].isin([0, 1])].copy()
    product_stats = df_binary.groupby('product').agg(
        total_reviews=('sentiment', 'count'),
        positive_pct=('sentiment', 'mean')
    ).reset_index()
    product_stats['positive_pct'] = (product_stats['positive_pct'] * 100).round(1)
    # Фильтруем товары с минимум 3 отзывами для статистической значимости
    product_stats = product_stats[product_stats['total_reviews'] >= 3]
    product_stats = product_stats.sort_values('positive_pct', ascending=False).head(n)
    return product_stats


def top_negative_words(df, n=5):
    """
    Топ n самых частых слов в негативных отзывах.

    Args:
        df: DataFrame с колонками 'text' и 'sentiment'
        n: количество слов

    Returns:
        list of tuples: [(word, count), ...]
    """
    negative_texts = df[df['sentiment'] == 0]['text'].dropna()
    all_words = []
    # Стоп-слова для английского текста
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'is', 'it', 'was', 'are', 'were', 'be', 'been',
        'has', 'have', 'had', 'do', 'does', 'did', 'not', 'no', 'this', 'that',
        'i', 'me', 'my', 'you', 'your', 'we', 'our', 'they', 'them', 'their',
        'he', 'she', 'his', 'her', 'its', 'what', 'which', 'who', 'whom',
        'so', 'if', 'than', 'too', 'very', 'can', 'will', 'just', 'don',
        'should', 'now', 'from', 'as', 'would', 'could', 'about', 'up',
        'out', 'all', 'there', 'when', 'one', 'more', 'also', 'after',
        'how', 'get', 'got', 'am', 't', 's', 'don\'t', 'doesn\'t', 'didn\'t',
        'won\'t', 'wouldn\'t', 'couldn\'t', 'shouldn\'t', 'isn\'t', 'aren\'t',
        'wasn\'t', 'weren\'t', 'haven\'t', 'hasn\'t', 'hadn\'t',
    }

    for text in negative_texts:
        words = re.findall(r'[a-zA-Z]+', text.lower())
        words = [w for w in words if len(w) > 2 and w not in stop_words]
        all_words.extend(words)

    counter = Counter(all_words)
    return counter.most_common(n)


def compute_metrics(y_true, y_pred):
    """Вычислить метрики классификации."""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    return {
        'Accuracy': round(accuracy_score(y_true, y_pred), 4),
        'Precision': round(precision_score(y_true, y_pred, zero_division=0), 4),
        'Recall': round(recall_score(y_true, y_pred, zero_division=0), 4),
        'F1': round(f1_score(y_true, y_pred, zero_division=0), 4),
    }
