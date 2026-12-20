import numpy as np
import pandas as pd
import pytest

from biovec.models import CrissCrossVec, DuplexVec, MismatchVec, NaiveVec
from biovec.models.pooled_encoder import PooledEncoder

# Every 3-gram pair the duplexes below can produce, including the mismatched ones.
TRAIN_DF = pd.DataFrame({
  "Top":    ["ACGTACGT", "TTGCAATG", "GGCCATAT", "ACGTACGT"],
  "Bottom": ["TGCATGCA", "AACGTTAC", "CCGGTATA", "TGAATGCA"],
})

MODEL_CLASSES = [DuplexVec, CrissCrossVec, MismatchVec, NaiveVec]


@pytest.fixture(params=MODEL_CLASSES, ids=lambda cls: cls.__name__)
def model(request, tmp_path):
  cls = request.param
  return cls(TRAIN_DF, n=3, size=8, corpus_file=str(tmp_path / f"{cls.__name__}_corpus.txt"))


@pytest.mark.parametrize("top,bottom", [("ACGTACGT", "TGCATGCA"), ("ACGTACGT", "TGAATGCA")])
def test_mean_pooling_matches_model_encode(model, top, bottom):
  pooled = PooledEncoder(model, pooling="mean").encode(top, bottom)
  np.testing.assert_array_equal(pooled, model.encode(top, bottom))


def test_sum_pooling_is_mean_times_token_count(model):
  top, bottom = "ACGTACGT", "TGCATGCA"
  n_tokens = len(top) - model.n + 1
  mean_vec = PooledEncoder(model, pooling="mean").encode(top, bottom)
  sum_vec = PooledEncoder(model, pooling="sum").encode(top, bottom)
  np.testing.assert_allclose(sum_vec, mean_vec * n_tokens, rtol=1e-5)


def test_sum_pooling_shape(model):
  vec = PooledEncoder(model, pooling="sum").encode("ACGTACGT", "TGCATGCA")
  expected = 2 * model.vector_size if isinstance(model, NaiveVec) else model.vector_size
  assert vec.shape == (expected,)


def test_sum_pooling_scales_with_length(tmp_path):
  model = DuplexVec(TRAIN_DF, n=3, size=8, corpus_file=str(tmp_path / "corpus.txt"))
  encoder = PooledEncoder(model, pooling="sum")
  short = encoder.encode("ACGTA", "TGCAT")
  doubled = encoder.encode("ACGTACGTA", "TGCATGCAT")
  # Longer duplex sums more tokens; mean pooling would not distinguish them this way.
  assert np.linalg.norm(doubled) > np.linalg.norm(short)


def test_invalid_pooling_raises(model):
  with pytest.raises(ValueError):
    PooledEncoder(model, pooling="max")


def test_unsupported_model_raises():
  with pytest.raises(TypeError):
    PooledEncoder(object(), pooling="sum")


def test_invalid_dna_raises(model):
  with pytest.raises(ValueError):
    PooledEncoder(model, pooling="sum").encode("ACGT#", "TGCAT")
