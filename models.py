"""
Обучение 5 моделей классификации тональности с GridSearchCV.
Сравнение метрик до и после подбора гиперпараметров.
"""
import numpy as np
import pandas as pd
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc, confusion_matrix
)
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from config import MODELS_CACHE_PATH
from utils import compute_metrics


def train_all_models(df, cache_path=None, force_retrain=False):
    if cache_path is None:
        cache_path = MODELS_CACHE_PATH

    if not force_retrain and os.path.exists(cache_path):
        try:
            with open(cache_path, 'rb') as f:
                cached = pickle.load(f)
            print("Модели загружены из кеша")
            return cached
        except Exception as e:
            print(f"Ошибка загрузки кеша: {e}")

    df_binary = df[df['sentiment'].isin([0, 1])].copy()
    X_texts = df_binary['text'].values
    y = df_binary['sentiment'].values.astype(int)

    print(f"Обучающих примеров: {len(X_texts)} (позитив: {sum(y)}, негатив: {len(y) - sum(y)})")

    # TF-IDF векторизация
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
    X_vec = vectorizer.fit_transform(X_texts)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42, stratify=y
    )

    models_config = {
        'LogisticRegression': {
            'model': LogisticRegression(random_state=42, max_iter=1000),
            'params': {
                'C': [0.1, 1.0, 10.0],
                'penalty': ['l2'],
                'solver': ['lbfgs', 'liblinear'],
            }
        },
        'RandomForest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
            }
        },
        'XGBoost': {
            'model': XGBClassifier(random_state=42, eval_metric='logloss', verbosity=0),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.2],
            }
        },
        'MLPClassifier': {
            'model': MLPClassifier(random_state=42, max_iter=500),
            'params': {
                'hidden_layer_sizes': [(64,), (128,), (64, 32)],
                'alpha': [0.0001, 0.001, 0.01],
                'learning_rate': ['constant', 'adaptive'],
            }
        },
        'CatBoost': {
            'model': CatBoostClassifier(random_seed=42, verbose=0),
            'params': {
                'depth': [4, 6, 8],
                'learning_rate': [0.01, 0.1, 0.2],
                'iterations': [100, 200, 300],
            }
        },
    }

    results_before = []
    results_after = []
    roc_data = {}
    confusion_matrices = {}
    trained_models = {}

    for name, config in models_config.items():
        print(f"\n{'='*50}")
        print(f"Обучение: {name}")
        print(f"{'='*50}")

        base_model = config['model'].__class__(**{
            k: v for k, v in config['model'].get_params().items()
            if k in config['model'].__class__().get_params()
        })

        if hasattr(base_model, 'random_state'):
            base_model.set_params(random_state=42)
        if isinstance(base_model, CatBoostClassifier):
            base_model.set_params(random_seed=42, verbose=0)
        if isinstance(base_model, XGBClassifier):
            base_model.set_params(eval_metric='logloss', verbosity=0)
        if isinstance(base_model, MLPClassifier):
            base_model.set_params(max_iter=500)

        base_model.fit(X_train, y_train)
        y_pred_base = base_model.predict(X_test)
        metrics_before = compute_metrics(y_test, y_pred_base)
        metrics_before['Модель'] = name
        results_before.append(metrics_before)
        print(f"  До GridSearch: F1={metrics_before['F1']:.4f}")

        print(f"  GridSearch ({len(config['params'])} параметров)...")
        grid = GridSearchCV(
            config['model'], config['params'],
            cv=3, scoring='f1', n_jobs=-1, verbose=0
        )
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_
        y_pred = best_model.predict(X_test)
        metrics_after = compute_metrics(y_test, y_pred)
        metrics_after['Модель'] = name
        metrics_after['Лучшие параметры'] = str(grid.best_params_)
        results_after.append(metrics_after)
        print(f"  После GridSearch: F1={metrics_after['F1']:.4f}")
        print(f"  Лучшие параметры: {grid.best_params_}")

        trained_models[name] = best_model

        if hasattr(best_model, 'predict_proba'):
            y_proba = best_model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_auc = auc(fpr, tpr)
            roc_data[name] = (fpr.tolist(), tpr.tolist(), float(roc_auc))

        cm = confusion_matrix(y_test, y_pred)
        confusion_matrices[name] = cm.tolist()

    df_before = pd.DataFrame(results_before)
    df_after = pd.DataFrame(results_after)

    best_idx = df_after['F1'].idxmax()
    best_model_name = df_after.loc[best_idx, 'Модель']
    best_model = trained_models[best_model_name]

    print(f"\n{'='*50}")
    print(f"ЛУЧШАЯ МОДЕЛЬ: {best_model_name} (F1={df_after.loc[best_idx, 'F1']:.4f})")
    print(f"{'='*50}")

    result = {
        'vectorizer': vectorizer,
        'best_model': best_model,
        'best_model_name': best_model_name,
        'results_before': df_before,
        'results_after': df_after,
        'roc_data': roc_data,
        'confusion_matrices': confusion_matrices,
        'models': trained_models,
        'X_test': X_test,
        'y_test': y_test,
    }

    try:
        with open(cache_path, 'wb') as f:
            pickle.dump(result, f)
        print(f"Модели сохранены в кеш: {cache_path}")
    except Exception as e:
        print(f"Не удалось сохранить кеш: {e}")

    return result


if __name__ == '__main__':
    from data_loader import load_csv_data
    df = load_csv_data()
    result = train_all_models(df, force_retrain=True)
    print("\nМетрики ДО GridSearch:")
    print(result['results_before'].to_string(index=False))
    print("\nМетрики ПОСЛЕ GridSearch:")
    print(result['results_after'].to_string(index=False))
