import pytest

from tabicl._sklearn.preprocessing import Shuffler


@pytest.mark.parametrize(
    "random_state, n_elements, expected",
    [
        (0, 2, [[0, 1], [1, 0]]),
        (0, 4, [[3, 2, 1, 0], [0, 1, 2, 3], [1, 3, 0, 2], [2, 0, 3, 1]]),
        (
            42,
            7,
            [
                [5, 2, 0, 6, 4, 3, 1],
                [6, 4, 5, 3, 1, 2, 0],
                [0, 3, 1, 5, 2, 6, 4],
                [3, 1, 6, 2, 0, 4, 5],
                [1, 6, 4, 0, 3, 5, 2],
                [4, 5, 2, 1, 6, 0, 3],
                [2, 0, 3, 4, 5, 1, 6],
            ],
        ),
    ],
)
def test_latin_shuffle_consistency(random_state, n_elements, expected):
    """The Latin-square permutations for a given seed must not change, since they
    determine the ensemble members and therefore the predictions.

    Non-regression test to make sure https://github.com/soda-inria/tabicl/pull/196 does not change the order.
    """
    shuffles = Shuffler(
        n_elements=n_elements, method="latin", random_state=random_state
    ).shuffle(n_estimators=4)

    assert shuffles == expected


@pytest.mark.parametrize(
    "method, n_orders", [("none", 1), ("shift", 5), ("latin", 5), ("random", 4)]
)
def test_shuffles_are_distinct_permutations(method, n_orders):
    """Every method returns permutations containing all elements, without repeating
    one.

    Note: "none" returns [list(range(n_elements))], "shift" and "latin" return all
    possible permutations and "random" returns `n_estimators` permutations.
    """
    shuffles = Shuffler(
        n_elements=5, method=method, random_state=0
    ).shuffle(n_estimators=4)

    assert len(shuffles) == n_orders
    assert all(sorted(shuffle) == list(range(5)) for shuffle in shuffles)
    assert len(set(map(tuple, shuffles))) == len(shuffles)
