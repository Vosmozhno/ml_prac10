import os
import uuid
import logging
import json
import pandas as pd
import plotly
import plotly.express as px
import plotly.graph_objects as go
from flask import Flask, render_template, request, make_response, redirect, url_for, session
from datetime import datetime

from config import SECRET_KEY, ADMIN_PASSWORD, LOG_PATH, MODELS_CACHE_PATH, EMBEDDINGS_PATH
from data_loader import load_csv_data, init_db, get_reviews_from_db, get_top_products, add_review_to_db, load_csv_to_db
from recommendations import RecommendationEngine
from utils import predict_sentiment
from clustering import get_embeddings, perform_clustering
import pickle

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format='%(asctime)s - UserID: %(user_id)s - Action: %(action)s - Result: %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = SECRET_KEY

df = None
rec_engine = None
ml_data = None

def init_app():
    global df, rec_engine, ml_data
    print("Инициализация приложения...")
    df = load_csv_data()
    init_db()
    load_csv_to_db(df)
    
    print("Загрузка рекомендательной системы...")
    rec_engine = RecommendationEngine(df)
    
    if os.path.exists(MODELS_CACHE_PATH):
        print("Загрузка ML моделей...")
        with open(MODELS_CACHE_PATH, 'rb') as f:
            ml_data = pickle.load(f)
    else:
        print("ВНИМАНИЕ: Модели не обучены! Сначала запустите models.py")

init_app()

@app.before_request
def assign_user_id():
    if 'user_id' not in request.cookies:
        request.user_id = str(uuid.uuid4())[:8]
    else:
        request.user_id = request.cookies.get('user_id')

def log_action(action, message):
    logger.info(message, extra={'user_id': request.user_id, 'action': action})

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    
    all_products = df['product'].unique().tolist()[:100]
    
    if request.method == 'POST':
        text = request.form.get('text')
        rating = int(request.form.get('rating'))
        product = request.form.get('product')
        
        if ml_data and text:
            model = ml_data['best_model']
            vectorizer = ml_data['vectorizer']
            label, confidence = predict_sentiment(text, model, vectorizer)
            prediction = label
            
            add_review_to_db(request.user_id, product, text, rating, label, confidence)
            
            rec_engine.add_rating(request.user_id, product, rating)
            log_action('add_review', f'Оценка: {rating}, Тональность: {label}')
    
    # Получение рекомендаций
    recs = rec_engine.recommend(request.user_id, top_n=5)
    
    # График: Распределение оценок (Plotly)
    db_reviews = get_reviews_from_db(limit=1000)
    fig_rating = px.histogram(db_reviews, x="rating", nbins=5, title="Распределение оценок",
                              color_discrete_sequence=['#636EFA'])
    graph_rating = json.dumps(fig_rating, cls=plotly.utils.PlotlyJSONEncoder)

    resp = make_response(render_template('index.html', 
                                         products=all_products,
                                         prediction=prediction, 
                                         confidence=confidence,
                                         recs=recs,
                                         graph_rating=graph_rating))
    
    if 'user_id' not in request.cookies:
        resp.set_cookie('user_id', request.user_id)
        log_action('new_user', 'Создан новый пользователь')
        
    log_action('view_page', 'Главная страница')
    return resp

@app.route('/products')
def products():
    top_products = get_top_products(top_n=50)
    log_action('view_page', 'Статистика по товарам')
    return render_template('products.html', tables=[top_products.to_html(classes='table table-dark table-striped', index=False)])

@app.route('/models')
def models():
    if not ml_data:
        return "Сначала обучите модели (запустите models.py)"
    
    before_html = ml_data['results_before'].to_html(classes='table table-dark', index=False)
    after_html = ml_data['results_after'].to_html(classes='table table-dark table-hover', index=False)
    
    # Построение ROC-кривых в Plotly
    fig = go.Figure()
    for name, (fpr, tpr, auc) in ml_data['roc_data'].items():
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f"{name} (AUC = {auc:.3f})"))
    fig.update_layout(title="ROC-кривые моделей", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", template="plotly_dark")
    roc_graph = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    
    log_action('view_page', 'Сравнение моделей')
    return render_template('models.html', before=before_html, after=after_html, roc_graph=roc_graph, best=ml_data['best_model_name'])

@app.route('/clusters')
def clusters():
    log_action('view_page', 'Кластеризация')
    
    # Берем сэмпл для визуализации
    sample_texts = df['text'].values[:2000]
    sample_sentiments = df['sentiment'].fillna(-1).values[:2000]
    
    embeddings = get_embeddings(sample_texts)
    cluster_data = perform_clustering(embeddings, sample_texts, sample_sentiments)
    
    coords = cluster_data['tsne_coords']
    labels = cluster_data['kmeans_labels']
    
    fig = px.scatter(
        x=[c[0] for c in coords], y=[c[1] for c in coords],
        color=[str(l) for l in labels],
        hover_name=cluster_data['texts'],
        title="t-SNE проекция кластеров отзывов (KMeans)",
        template="plotly_dark"
    )
    fig.update_traces(marker=dict(size=6, opacity=0.7))
    scatter_graph = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
    
    return render_template('clusters.html', scatter_graph=scatter_graph, clusters_info=cluster_data['cluster_info_kmeans'])

@app.route('/logs', methods=['GET', 'POST'])
def view_logs():
    if request.method == 'POST':
        if request.form.get('password') == ADMIN_PASSWORD:
            session['admin'] = True
    
    if not session.get('admin'):
        return render_template('login.html')
        
    try:
        with open(LOG_PATH, 'r', encoding='utf-8') as f:
            lines = f.readlines()[-50:] # Последние 50 записей
    except FileNotFoundError:
        lines = ["Файл логов пока не создан."]
        
    return render_template('logs.html', logs=reversed(lines))

if __name__ == '__main__':
    app.run(debug=True)