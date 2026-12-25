"""Tests for fine-tuning on data where some classes have only a few samples."""

import numpy as np
import pytest
import transformers  # noqa: F401

from tabicl import FinetunedTabICLClassifier
from tabicl._finetune.data import iter_epoch_meta_batches

from conftest import model_path


def _imbalanced_data(class_counts):
    y = np.repeat(np.arange(len(class_counts)), class_counts)
    X = np.random.default_rng(0).normal(size=(len(y), 3))
    X[:, 0] = y  # lets the tests recover the class of each row
    return X, y


@pytest.mark.parametrize(
    "class_counts, max_chunk_size, query_ratio",
    [
        ([150, 100, 3], 100, 0.2),  # the rare class has the highest label
        ([150, 3, 100], 100, 0.2),  # chunks without the rare class have a gap in their labels
        ([150, 2, 100], 1000, 0.9),  # the query can take every sample of the rare class
    ],
)
def test_meta_batches_with_rare_classes(class_counts, max_chunk_size, query_ratio):
    X, y = _imbalanced_data(class_counts)
    for epoch_seed in range(10):
        batches = iter_epoch_meta_batches(
            X,
            y,
            classification=True,
            n_estimators=2,
            max_chunk_size=max_chunk_size,
            query_ratio=query_ratio,
            epoch_seed=epoch_seed,
            preprocessing_seed=0,
            norm_methods="none",
            feat_shuffle_method="none",
            class_shuffle_method="shift",
            outlier_threshold=4.0,
        )
        for batch in batches:
            assert batch.y_query.shape[1] > 0
            for X_member, y_train, y_query in zip(batch.X, batch.y_train, batch.y_query):
                context_labels = set(y_train.int().tolist())
                assert context_labels == set(range(len(context_labels)))
                assert set(y_query.tolist()) <= context_labels

                # Each class keeps a single label across the context and the query.
                labels = y_train.int().tolist() + y_query.tolist()
                assert len(set(zip(X_member[:, 0].tolist(), labels))) == len(context_labels)


def test_fit_with_rare_class():
    X, y = _imbalanced_data([150, 3, 100])
    clf = FinetunedTabICLClassifier(
        epochs=3,
        max_data_size=100,
        n_estimators_finetune=1,
        n_estimators_validation=1,
        n_estimators_inference=1,
        eval_metric="log_loss",
        amp=False,
        device="cpu",
        **model_path("classifier"),
    )
    clf.fit(X, y)
    assert clf.predict_proba(X[:5]).shape == (5, 3)
