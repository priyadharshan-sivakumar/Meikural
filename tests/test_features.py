import numpy as np

from signova_features import transform_sequences


def test_transform_sequences_zero_input_contract():
    seq = np.zeros((30, 128), dtype=np.float32)
    out = transform_sequences(seq)
    assert out.shape == (1, 5940)
    assert np.isfinite(out).all()


def test_transform_sequences_nonzero_input_contract():
    rng = np.random.default_rng(42)
    seq = rng.uniform(0.1, 0.9, size=(30, 128)).astype(np.float32)
    out = transform_sequences(seq)
    assert out.shape == (1, 5940)
    assert np.isfinite(out).all()
