import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def build_user_item_matrix(df):
    ratings = df.groupby(['user_id', 'product'])['rating'].mean().reset_index()
    matrix = ratings.pivot(index='user_id', columns='product', values='rating')
    return matrix


def get_user_similarity(matrix):
    filled = matrix.fillna(0)
    similarity = cosine_similarity(filled)
    sim_df = pd.DataFrame(similarity, index=matrix.index, columns=matrix.index)
    return sim_df


def recommend_for_user(user_id, matrix, sim_df, top_n=5, k_neighbors=10):
    if user_id not in matrix.index:
        avg_ratings = matrix.mean(axis=0).dropna().sort_values(ascending=False)
        return [(p, round(r, 2)) for p, r in avg_ratings.head(top_n).items()]

    user_ratings = matrix.loc[user_id]
    unrated = user_ratings[user_ratings.isna()].index.tolist()

    if not unrated:
        rated = user_ratings.dropna().sort_values(ascending=False)
        return [(p, round(r, 2)) for p, r in rated.head(top_n).items()]

    user_sim = sim_df[user_id].drop(user_id).sort_values(ascending=False)
    neighbors = user_sim.head(k_neighbors)

    predictions = {}
    for product in unrated:
        neighbor_ratings = []
        neighbor_weights = []
        for neighbor_id, sim_score in neighbors.items():
            if not np.isnan(matrix.loc[neighbor_id, product]):
                neighbor_ratings.append(matrix.loc[neighbor_id, product])
                neighbor_weights.append(sim_score)

        if neighbor_ratings and sum(neighbor_weights) > 0:
            pred = np.average(neighbor_ratings, weights=neighbor_weights)
            predictions[product] = pred

    sorted_preds = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
    return [(p, round(r, 2)) for p, r in sorted_preds[:top_n]]


def get_product_display_name(product_id, df):
    subset = df[df['product'] == product_id]
    if 'summary' in subset.columns and len(subset) > 0:
        summaries = subset['summary'].value_counts()
        if len(summaries) > 0:
            name = str(summaries.index[0])
            if len(name) > 60:
                name = name[:57] + "..."
            return name
    return product_id


class RecommendationEngine:

    def __init__(self, df):
        self.df = df
        self.matrix = build_user_item_matrix(df)
        self.sim_df = get_user_similarity(self.matrix)
        self._product_names = {}

    def recommend(self, user_id, top_n=5):
        recs = recommend_for_user(user_id, self.matrix, self.sim_df, top_n)
        result = []
        for product_id, pred_rating in recs:
            name = self._get_product_name(product_id)
            result.append({
                'product_id': product_id,
                'product_name': name,
                'predicted_rating': pred_rating,
            })
        return result

    def _get_product_name(self, product_id):
        if product_id not in self._product_names:
            self._product_names[product_id] = get_product_display_name(product_id, self.df)
        return self._product_names[product_id]

    def add_rating(self, user_id, product_id, rating):
        if user_id in self.matrix.index and product_id in self.matrix.columns:
            self.matrix.loc[user_id, product_id] = rating
        elif user_id in self.matrix.index:
            self.matrix[product_id] = np.nan
            self.matrix.loc[user_id, product_id] = rating
        else:
            new_row = pd.Series(np.nan, index=self.matrix.columns, name=user_id)
            if product_id in self.matrix.columns:
                new_row[product_id] = rating
            self.matrix = pd.concat([self.matrix, new_row.to_frame().T])
            if product_id not in self.matrix.columns:
                self.matrix[product_id] = np.nan
                self.matrix.loc[user_id, product_id] = rating

        self.sim_df = get_user_similarity(self.matrix)


if __name__ == '__main__':
    from data_loader import load_csv_data
    df = load_csv_data()

    engine = RecommendationEngine(df)

    test_users = df['user_id'].value_counts().head(3).index.tolist()
    for uid in test_users:
        recs = engine.recommend(uid, top_n=3)
        print(f"\nРекомендации для {uid}:")
        for r in recs:
            print(f"  → {r['product_name']} (предсказанный рейтинг: {r['predicted_rating']})")
