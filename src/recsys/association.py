"""R4: Apriori / FP-Growth, luật một phim ở vế phải. TODO theo protocol v1.0 §3–6."""


class Recommender:
    def fit(self, fit_ratings, movies, config):
        """Chỉ học từ fit; không đọc holdout. Trả self sau khi fit."""
        raise NotImplementedError("R4: implement association.fit")

    def recommend(self, user_id, candidates, top_k=10):
        """Trả list[(movie_id, score)] chưa fallback; chỉ trong candidates."""
        raise NotImplementedError("R4: implement association.recommend")
