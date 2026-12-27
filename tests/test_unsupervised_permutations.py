"""score_samples must average over n_permutations feature orderings."""

import numpy as np
import pytest

from tabicl import TabICLUnsupervised


@pytest.mark.parametrize(("n_permutations", "n_orderings"), [(1, 1), (2, 2), (4, 4), (20, 12)])
def test_score_samples_uses_n_permutations_orderings(n_permutations, n_orderings):
    X = np.zeros((10, 12))
    model = TabICLUnsupervised(device="cpu")
    # no conditional model is fitted, so no checkpoint is needed
    model.X_, model.n_features_in_ = X, 12
    orderings = []
    model._compute_log_density = lambda X, perm, rng: orderings.append(tuple(perm)) or np.zeros(len(X))

    model.score_samples(X[:2], n_permutations=n_permutations)

    assert len(set(orderings)) == len(orderings) == n_orderings
