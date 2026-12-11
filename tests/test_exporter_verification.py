import numpy as np

from scripts.exporter_verification import hhi_inverse


def test_hhi_inverse_is_undefined_when_all_index_weights_are_zero():
    assert hhi_inverse(np.zeros(4)) is None


def test_hhi_inverse_for_equal_weights():
    assert hhi_inverse(np.array([0.5, 0.5])) == 2.0
