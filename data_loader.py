import pandas as pd
import numpy as np
import sqlite3
import os
from datetime import datetime
from config import CSV_PATH, DB_PATH


def load_csv_data(csv_path=None):
    if csv_path is None:
        csv_path = CSV_PATH

    df = pd.read_csv(csv_path)
    df = df.rename(columns={
        'reviewText': 'text',
        'overall': 'rating',
        'asin': 'product',
        'reviewTime': 'date',
        'reviewerID': 'user_id',
        'reviewerName': 'user_name',
    })

    df = df.dropna(subset=['text'])

    df['date'] = pd.to_datetime(df['date'], format='%m %d, %Y', errors='coerce')
    df['sentiment'] = df['rating'].apply(
        lambda r: 1 if r >= 4 else (0 if r <= 2 else np.nan)
    )

    df['user_name'] = df['user_name'].fillna('Anonymous')

    np.random.seed(42)
    df['phone'] = [
        f"+7{np.random.randint(900, 999)}{np.random.randint(1000000, 9999999)}"
        for _ in range(len(df))
    ]

    df['rating'] = df['rating'].astype(int)

    df = df.reset_index(drop=True)
    return df


def get_product_names(df):
    products = df['product'].unique()
    product_names = {}
    for p in products:
        subset = df[df['product'] == p]
        if 'summary' in subset.columns:
            most_common_summary = subset['summary'].mode()
            if len(most_common_summary) > 0:
                name = str(most_common_summary.iloc[0])[:50]
            else:
                name = p[:10]
        else:
            name = p[:10]
        product_names[p] = name
    return product_names


def init_db(db_path=None):
    if db_path is None:
        db_path = DB_PATH

    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            product TEXT NOT NULL,
            text TEXT NOT NULL,
            rating INTEGER NOT NULL,
            sentiment_pred TEXT,
            confidence REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()


def load_csv_to_db(df, db_path=None):
    if db_path is None:
        db_path = DB_PATH

    conn = sqlite3.connect(db_path)
    c = conn.cursor()

    c.execute('SELECT COUNT(*) FROM reviews')
    count = c.fetchone()[0]

    if count == 0:
        for _, row in df.iterrows():
            sentiment_label = 'позитивный' if row['sentiment'] == 1 else (
                'негативный' if row['sentiment'] == 0 else 'нейтральный'
            )
            c.execute('''
                INSERT INTO reviews (user_id, product, text, rating, sentiment_pred, confidence, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                row['user_id'], row['product'], row['text'],
                int(row['rating']), sentiment_label, None,
                row['date'].strftime('%Y-%m-%d %H:%M:%S') if pd.notna(row['date']) else None
            ))
        conn.commit()
        print(f"Загружено {len(df)} записей в SQLite")
    else:
        print(f"БД уже содержит {count} записей, пропускаем загрузку")

    conn.close()


def add_review_to_db(user_id, product, text, rating, sentiment_pred, confidence, db_path=None):
    if db_path is None:
        db_path = DB_PATH

    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute('''
        INSERT INTO reviews (user_id, product, text, rating, sentiment_pred, confidence, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (user_id, product, text, rating, sentiment_pred, confidence,
          datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
    conn.commit()
    conn.close()


def get_reviews_from_db(db_path=None, limit=None):
    if db_path is None:
        db_path = DB_PATH

    conn = sqlite3.connect(db_path)
    query = 'SELECT * FROM reviews ORDER BY created_at DESC'
    if limit:
        query += f' LIMIT {limit}'
    df = pd.read_sql(query, conn)
    conn.close()
    return df


def get_top_products(db_path=None, top_n=50):
    if db_path is None:
        db_path = DB_PATH

    conn = sqlite3.connect(db_path)
    query = '''
        SELECT product,
               COUNT(*) as review_count,
               AVG(rating) as avg_rating,
               SUM(CASE WHEN sentiment_pred = 'позитивный' THEN 1 ELSE 0 END) * 100.0 / COUNT(*) as positive_pct
        FROM reviews
        GROUP BY product
        ORDER BY review_count DESC
        LIMIT ?
    '''
    df = pd.read_sql(query, conn, params=(top_n,))
    conn.close()
    return df


if __name__ == '__main__':
    df = load_csv_data()
    print(f"Загружено {len(df)} записей из CSV")
    print(f"Колонки: {list(df.columns)}")
    print(f"Распределение рейтингов:\n{df['rating'].value_counts().sort_index()}")
    print(f"Распределение тональности:\n{df['sentiment'].value_counts()}")
    init_db()
    load_csv_to_db(df)
