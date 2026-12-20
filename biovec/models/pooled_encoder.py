import numpy as np

from .duplex_vec import DuplexVec, generate_duplex_tokens, is_valid_dna
from .criss_cross_vec import CrissCrossVec, generate_criss_cross_tokens
from .mismatch_vec import MismatchVec, generate_mismatch_ngrams
from .naive_vec import NaiveVec, split_ngrams

POOLING_FUNCTIONS = {
    "mean": np.mean,
    "sum": np.sum,
}


class PooledEncoder:
    """
    Re-pool an already-trained duplex encoder's token vectors with a chosen
    aggregation ("mean" or "sum"), without retraining or modifying the
    underlying Word2Vec model.

    Every encoder in this package mean-pools its token vectors. Wrapping the
    *same* trained model in PooledEncoder(model, "sum") isolates the pooling
    choice as the only thing that differs between ablation arms -- the token
    vectors themselves are identical. PooledEncoder(model, "mean") reproduces
    model.encode() exactly.

    Mean pooling is length-invariant by construction; sum pooling is not
    (a duplex with k tokens sums k vectors), so sum pooling implicitly
    carries sequence length into the embedding -- the original ProtVec paper
    also sums n-gram vectors.

    Supports DuplexVec, CrissCrossVec, MismatchVec, and NaiveVec. NaiveVec is
    pooled per strand (skipping out-of-vocabulary n-grams, as NaiveVec does)
    and the two strand vectors are concatenated.
    """

    def __init__(self, model, pooling: str = "sum"):
        if pooling not in POOLING_FUNCTIONS:
            raise ValueError(f"Unknown pooling '{pooling}'. Expected one of: {list(POOLING_FUNCTIONS)}")
        if not isinstance(model, (DuplexVec, CrissCrossVec, MismatchVec, NaiveVec)):
            raise TypeError(f"Unsupported model type: {model.__class__.__name__}")

        self.model = model
        self.pooling = pooling
        self._pool = POOLING_FUNCTIONS[pooling]

    @property
    def n(self) -> int:
        return self.model.n

    @property
    def vector_size(self) -> int:
        return self.model.vector_size

    def _tokenize(self, top: str, bottom: str) -> list:
        if isinstance(self.model, DuplexVec):
            return generate_duplex_tokens(top, bottom, self.n)
        if isinstance(self.model, CrissCrossVec):
            return generate_criss_cross_tokens(top, bottom, self.n)
        return generate_mismatch_ngrams(top, bottom, self.n)

    def _pool_strand(self, seq: str) -> np.ndarray:
        ngrams = split_ngrams(seq, self.n)
        vecs = [self.model.wv[g] for g in ngrams if g in self.model.wv]
        return self._pool(vecs, axis=0) if vecs else np.zeros(self.vector_size)

    def encode(self, top: str, bottom: str) -> np.ndarray:
        top = top.strip().upper()
        bottom = bottom.strip().upper()

        if not is_valid_dna(top) or not is_valid_dna(bottom):
            raise ValueError(f"Encode: Invalid DNA Sequence: {top}-{bottom}")

        if isinstance(self.model, NaiveVec):
            return np.concatenate([self._pool_strand(top), self._pool_strand(bottom)])

        if len(top) != len(bottom):
            raise ValueError("Encode: Top and Bottom must be of the same length.")

        vecs = []
        for token in self._tokenize(top, bottom):
            try:
                vecs.append(self.model.wv[token])
            except KeyError:
                raise Exception("Model has never trained this token: " + token)

        return self._pool(vecs, axis=0) if vecs else np.zeros(self.vector_size)
