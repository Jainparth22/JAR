"""
The models that are compared. Every one learns its preprocessing from the
training rows it is given and nothing else.

The scikit-learn models need no deep learning library. The neural models need
TensorFlow and are imported only when used.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .data import categorical_columns


def one_hot(x):
    categorical = categorical_columns(x)
    numeric = [c for c in x.columns if c not in categorical]
    return ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])


def logistic(x, class_weight=None, c=0.3):
    return make_pipeline(one_hot(x), LogisticRegression(C=c, class_weight=class_weight, max_iter=5000))


def always_stays(x, seed=0):
    return make_pipeline(one_hot(x), DummyClassifier(strategy="prior"))


def random_forest(x, seed=0):
    return make_pipeline(one_hot(x), RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1))


def boosting(x, seed=0):
    return make_pipeline(one_hot(x), HistGradientBoostingClassifier(
        learning_rate=0.03, max_depth=3, max_iter=200, l2_regularization=1.0, random_state=seed))


class KerasModel:
    """
    Base class for the neural models: preprocessing, an inner validation split
    for early stopping (never the evaluation rows), and a scikit-learn style API.
    """

    def __init__(self, seed=0, class_weight=None):
        self.seed, self.class_weight = seed, class_weight

    def fit(self, x, y):
        import tensorflow as tf

        tf.keras.utils.set_random_seed(self.seed)
        x_fit, x_stop, y_fit, y_stop = train_test_split(
            x, y, test_size=0.15, stratify=y, random_state=self.seed)
        self._prepare(x_fit)
        self.model = self._build()
        self.model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
        weights = None
        if self.class_weight == "balanced":
            share = float(np.mean(y_fit))
            weights = {0: 0.5 / (1 - share), 1: 0.5 / share}
        self.model.fit(
            self._inputs(x_fit), np.asarray(y_fit), verbose=0, epochs=150, batch_size=32,
            class_weight=weights, validation_data=(self._inputs(x_stop), np.asarray(y_stop)),
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True)])
        return self

    def predict_proba(self, x):
        p = self.model(self._inputs(x), training=False).numpy().ravel()
        return np.column_stack([1 - p, p])


class MLP(KerasModel):
    def _prepare(self, x):
        self.transform = one_hot(x).fit(x)
        self.width = self.transform.transform(x[:1]).shape[1]

    def _inputs(self, x):
        return self.transform.transform(x).astype("float32")

    def _build(self):
        from tensorflow.keras import Sequential, layers, regularizers

        return Sequential([
            layers.Input((self.width,)),
            layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-3)),
            layers.Dropout(0.4),
            layers.Dense(16, activation="relu", kernel_regularizer=regularizers.l2(1e-3)),
            layers.Dense(1, activation="sigmoid"),
        ])


class AutoencoderMLP(MLP):
    """First learn to compress the inputs, then classify from the compressed code."""

    code_size = 16

    def fit(self, x, y):
        import tensorflow as tf
        from tensorflow.keras import Model, layers

        tf.keras.utils.set_random_seed(self.seed)
        self._prepare(x)
        values = self._inputs(x)
        inputs = layers.Input((self.width,))
        code = layers.Dense(self.code_size, activation="relu")(layers.Dense(48, activation="relu")(inputs))
        output = layers.Dense(self.width)(layers.Dense(48, activation="relu")(code))
        autoencoder = Model(inputs, output)
        autoencoder.compile(optimizer="adam", loss="mse")
        history = autoencoder.fit(
            values, values, verbose=0, epochs=150, batch_size=32, validation_split=0.15,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])
        self.reconstruction_error = float(min(history.history["val_loss"]))
        self.encoder = Model(inputs, code)
        # A logistic regression on the code, so any difference comes from the representation.
        self.head = LogisticRegression(C=0.3, class_weight=self.class_weight, max_iter=5000)
        self.head.fit(self.encoder(values, training=False).numpy(), y)
        return self

    def predict_proba(self, x):
        return self.head.predict_proba(self.encoder(self._inputs(x), training=False).numpy())


class FeatureAttention(KerasModel):
    """
    Attention across columns: every column becomes its own vector ("token"), and
    self-attention lets columns look at each other. A small version of the
    feature-tokeniser transformer idea for tables.
    """

    size = 8

    def _prepare(self, x):
        self.categorical = categorical_columns(x)
        self.numeric = [c for c in x.columns if c not in self.categorical]
        self.scaler = StandardScaler().fit(x[self.numeric])
        self.ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(x[self.categorical])
        self.levels = [len(c) for c in self.ordinal.categories_]

    def _inputs(self, x):
        numbers = self.scaler.transform(x[self.numeric]).astype("float32")
        codes = (self.ordinal.transform(x[self.categorical]) + 1).astype("int32")  # 0 = unseen
        return [numbers, codes]

    def _build(self):
        import tensorflow as tf
        from tensorflow.keras import Model, layers

        size, count = self.size, len(self.numeric)

        class NumberTokens(layers.Layer):
            def build(self, shape):
                self.weight = self.add_weight(name="weight", shape=(count, size), initializer="glorot_uniform")
                self.offset = self.add_weight(name="offset", shape=(count, size), initializer="glorot_uniform")

            def call(self, values):
                return values[:, :, None] * self.weight[None] + self.offset[None]

        numbers = layers.Input((count,))
        codes = layers.Input((len(self.categorical),), dtype="int32")
        tokens = [NumberTokens()(numbers)]
        for i, levels in enumerate(self.levels):
            column = layers.Lambda(lambda c, i=i: c[:, i:i + 1], output_shape=(1,))(codes)
            tokens.append(layers.Embedding(levels + 1, size)(column))
        tokens = layers.Concatenate(axis=1)(tokens)
        attended = layers.MultiHeadAttention(num_heads=2, key_dim=size, dropout=0.2)(tokens, tokens)
        tokens = layers.LayerNormalization()(tokens + attended)
        feed = layers.Dense(size)(layers.Dense(2 * size, activation="relu")(tokens))
        tokens = layers.LayerNormalization()(tokens + feed)
        pooled = layers.Dropout(0.3)(layers.Flatten()(tokens))
        output = layers.Dense(1, activation="sigmoid", kernel_regularizer=tf.keras.regularizers.l2(1e-2))(pooled)
        return Model([numbers, codes], output)
