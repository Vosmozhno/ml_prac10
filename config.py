"""Конфигурация проекта."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, 'Musical_instruments_reviews.csv')
DB_PATH = os.path.join(BASE_DIR, 'reviews.db')
LOG_PATH = os.path.join(BASE_DIR, 'app.log')
REPORT_PATH = os.path.join(BASE_DIR, 'student_report.png')
EMBEDDINGS_PATH = os.path.join(BASE_DIR, 'embeddings.npy')
MODELS_CACHE_PATH = os.path.join(BASE_DIR, 'models_cache.pkl')

# SentenceTransformer model name
ST_MODEL_NAME = 'all-MiniLM-L6-v2'

# Количество кластеров для KMeans
KMEANS_CLUSTERS = 6

# Секретный ключ Flask
SECRET_KEY = 'ml-review-analysis-secret-key-2024'

# Пароль администратора для страницы логов
ADMIN_PASSWORD = 'admin123'
