"""A classifier that averages many strongly regularized linear models."""

import numpy as np
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression


class BaggedRidge(ClassifierMixin, BaseEstimator):
    """
    Each model is a least squares fit with a ridge penalty, on a random half of the features and on recordings drawn with
    replacement within each class. The average is turned into a probability with a logistic curve, which is fitted to
    scores from the models that didn't see the recording.
    """

    def __init__(self, n_models=50, feature_share=0.5, penalty=0.1, random_state=None, limit=10):
        """
        :param n_models: The number of models to average.
        :param feature_share: The share of the features that each model uses.
        :param penalty: The ridge penalty per feature used, for the mean squared error of standardized features.
        :param random_state: The seed of the random draws.
        :param limit: The standardized features are cut at +- this value.
        """
        self.n_models = n_models
        self.feature_share = feature_share
        self.penalty = penalty
        self.random_state = random_state
        self.limit = limit

    def fit(self, X, y):
        """
        Fits the models.
        :param X: A DataFrame with the features. Its index must have the level 'recording'.
        :param y: The class of each row, 0 or 1.
        """
        self.classes_ = np.array([0, 1])
        recordings, recording_of_row = np.unique(X.index.get_level_values('recording'), return_inverse=True)
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.center_, self.scale_ = X.mean(axis=0), X.std(axis=0)
        self.scale_[self.scale_ < 1e-6] = 1
        X = self._standardize(X)

        rng = np.random.default_rng(self.random_state)
        n_features = int(X.shape[1] * self.feature_share)
        recordings_by_class = [np.unique(recording_of_row[y == label]) for label in self.classes_]
        self.coef_, self.intercept_ = np.zeros(X.shape[1]), 0.0
        unseen_sum, unseen_count = np.zeros(len(y)), np.zeros(len(y))

        for _ in range(self.n_models):
            drawn = np.concatenate([rng.choice(options, len(options)) for options in recordings_by_class])
            weights = np.bincount(drawn, minlength=len(recordings))[recording_of_row]
            columns = rng.choice(X.shape[1], n_features, replace=False)
            coef = np.zeros(X.shape[1])
            coef[columns], intercept = self._fit_ridge(X[:, columns], y, weights / weights.sum())
            self.coef_ += coef / self.n_models
            self.intercept_ += intercept / self.n_models

            unseen = weights == 0
            unseen_sum[unseen] += X[unseen] @ coef + intercept
            unseen_count[unseen] += 1

        self._fit_probabilities(unseen_sum, unseen_count, y)
        return self

    def _standardize(self, X):
        return np.clip((X - self.center_) / self.scale_, -self.limit, self.limit)

    def _fit_ridge(self, X, y, weights):
        center, mean = weights @ X, weights @ y
        X = X - center
        weighted = (X * weights[:, np.newaxis]).T
        covariance = weighted @ X
        covariance[np.diag_indices_from(covariance)] += self.penalty * X.shape[1]
        coef = np.linalg.solve(covariance, weighted @ (y - mean))
        return coef, mean - center @ coef

    def _fit_probabilities(self, unseen_sum, unseen_count, y):
        """Sets the slope and offset of the curve from scores to log-odds."""
        seen = unseen_count == 0
        scores = unseen_sum[~seen] / unseen_count[~seen]
        spread = scores.std()
        if len(set(y[~seen])) < 2:
            # The only recording of a class is in every model
            self.slope_, self.offset_ = 1 / spread, logit(y.mean())
            return
        curve = LogisticRegression(alpha=1e-3, max_iter=500).fit(scores[:, np.newaxis] / spread, y[~seen])
        # With few recordings the slope can be negative by chance. The order of the scores has to stay the same
        self.slope_, self.offset_ = max(curve.coef_[0, 0], 0.1) / spread, curve.intercept_[0]

    def predict_proba(self, X):
        scores = self._standardize(np.asarray(X, dtype=float)) @ self.coef_ + self.intercept_
        preictal = expit(self.slope_ * scores + self.offset_)
        return np.stack([1 - preictal, preictal], axis=1)

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] > 0.5).astype(int)]
