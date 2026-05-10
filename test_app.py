import pytest
import pandas as pd
from utils import mask_phone, mask_name, predict_sentiment, compute_metrics
from recommendations import build_user_item_matrix

def test_mask_phone():
    assert mask_phone("+79001234567") == "+790***4567"
    assert mask_phone("123") == "123"

def test_mask_name():
    assert mask_name("John") == "Jo**"
    assert mask_name("Alexander") == "Al***er"
    assert mask_name("Leo") == "L**"

def test_metrics_computation():
    y_true = [1, 0, 1, 1, 0]
    y_pred = [1, 0, 0, 1, 0]
    metrics = compute_metrics(y_true, y_pred)
    assert metrics['Accuracy'] == 0.8
    assert metrics['Precision'] == 1.0

class MockModel:
    def predict(self, X): return [1]
    def predict_proba(self, X): return [[0.1, 0.9]]

class MockVectorizer:
    def transform(self, texts): return texts

def test_predict_sentiment():
    model = MockModel()
    vectorizer = MockVectorizer()
    label, conf = predict_sentiment("Great product!", model, vectorizer)
    assert label == "позитивный"
    assert conf == 0.9

def test_build_user_item_matrix():
    data = {
        'user_id': ['U1', 'U1', 'U2', 'U3'],
        'product': ['P1', 'P2', 'P1', 'P3'],
        'rating': [5, 4, 3, 5]
    }
    df = pd.DataFrame(data)
    matrix = build_user_item_matrix(df)
    assert matrix.shape == (3, 3)
    assert matrix.loc['U1', 'P1'] == 5.0
    assert pd.isna(matrix.loc['U2', 'P2'])
    