from tabicl._sklearn.preprocessing import Shuffler


def test_latin_shuffle_is_stable():
    """The Latin-square permutations for a given seed must not change, since they
    determine the ensemble members and therefore the predictions."""
    shuffles = Shuffler(n_elements=4, method="latin", random_state=0).shuffle(n_estimators=4)

    assert shuffles == [[3, 2, 1, 0], [0, 1, 2, 3], [1, 3, 0, 2], [2, 0, 3, 1]]
