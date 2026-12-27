import numpy as np
from collections import Counter


class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf_node(self):
        return self.value is not None


class DecisionTreeScratch:
    def __init__(self, min_samples_split=2, max_depth=10, n_features=None, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng()
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.n_features = n_features
        self.root = None

    def fit(self, X, y):
        n_total_features = X.shape[1]
        if self.n_features is None:
            self.n_features = n_total_features
        else:
            self.n_features = min(self.n_features, n_total_features)

        self.root = self._grow_tree(X, y)

    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _grow_tree(self, X, y, depth=0):
        n_samples, n_features = X.shape

        if n_samples == 0 or len(y) == 0:
            return Node(value=0)

        n_labels = len(np.unique(y))

        if (
            depth >= self.max_depth
            or n_labels == 1
            or n_samples < self.min_samples_split
        ):
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        feat_idxs = self.rng.choice(n_features, self.n_features, replace=False)

        best_feature, best_threshold, best_gain = self._best_split(X, y, feat_idxs)

        if best_feature is None or best_gain <= 0:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        left_idxs, right_idxs = self._split(X[:, best_feature], best_threshold)

        if len(left_idxs) == 0 or len(right_idxs) == 0:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth + 1)

        return Node(best_feature, best_threshold, left, right)

    def _best_split(self, X, y, feat_idxs):
        best_gain = -1
        split_idx, split_threshold = None, None

        for feat_idx in feat_idxs:
            X_column = X[:, feat_idx]
            thresholds = np.unique(X_column)

            for threshold in thresholds:
                gain = self._information_gain(y, X_column, threshold)

                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_threshold = threshold

        return split_idx, split_threshold, best_gain

    def _information_gain(self, y, X_column, threshold):
        if len(y) == 0:
            return 0

        parent_entropy = self._entropy(y)
        left_idxs, right_idxs = self._split(X_column, threshold)

        if len(left_idxs) == 0 or len(right_idxs) == 0:
            return 0

        n = len(y)
        n_left, n_right = len(left_idxs), len(right_idxs)

        e_left = self._entropy(y[left_idxs])
        e_right = self._entropy(y[right_idxs])

        child_entropy = (n_left / n) * e_left + (n_right / n) * e_right
        information_gain = parent_entropy - child_entropy

        return information_gain

    def _split(self, X_column, threshold):
        left_idxs = np.argwhere(X_column <= threshold).flatten()
        right_idxs = np.argwhere(X_column > threshold).flatten()
        return left_idxs, right_idxs

    def _entropy(self, y):
        if len(y) == 0:
            return 0

        hist = np.bincount(y)
        ps = hist / len(y)
        return -np.sum([p * np.log2(p) for p in ps if p > 0])

    def _most_common_label(self, y):
        if len(y) == 0:
            return 0
        counter = Counter(y)
        return counter.most_common(1)[0][0]

    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value

        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)


class RandomForestScratch:
    def __init__(self, n_trees=100, max_depth=10, min_samples_split=2, n_features=None, random_state=None):
        self.random_state = random_state
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features
        self.trees = []

    def fit(self, X, y):
        self.trees = []
        self.rng = np.random.default_rng(self.random_state)

        for _ in range(self.n_trees):
            tree = DecisionTreeScratch(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                n_features=self.n_features,
                rng=self.rng,
            )

            X_sample, y_sample = self._bootstrap_samples(X, y)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X):
        proba = self.predict_proba(X)
        return np.array([1 if p[1] >= 0.5 else 0 for p in proba])

    def predict_proba(self, X):
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        tree_preds = np.swapaxes(tree_preds, 0, 1)

        probabilities = []
        for preds_for_one_sample in tree_preds:
            count_1 = np.sum(preds_for_one_sample == 1)
            count_0 = np.sum(preds_for_one_sample == 0)

            prob_1 = count_1 / len(preds_for_one_sample)
            prob_0 = count_0 / len(preds_for_one_sample)

            probabilities.append([prob_0, prob_1])

        return np.array(probabilities)

    def _bootstrap_samples(self, X, y):
        n_samples = X.shape[0]
        idxs = self.rng.choice(n_samples, n_samples, replace=True)
        return X[idxs], y[idxs]
