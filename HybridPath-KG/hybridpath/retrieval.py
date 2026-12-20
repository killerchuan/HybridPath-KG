from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np


def _features(text: str) -> list[str]:
    compact = "".join(ch for ch in text if not ch.isspace())
    chars = list(compact)
    grams = chars[:]
    grams += ["".join(chars[i : i + 2]) for i in range(len(chars) - 1)]
    grams += ["".join(chars[i : i + 3]) for i in range(len(chars) - 2)]
    return grams


def hashed_embedding(text: str, dimension: int = 512) -> np.ndarray:
    """Signed feature hashing of character 1/2/3-grams; deterministic across runs."""
    vector = np.zeros(dimension, dtype=np.float64)
    for token in _features(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        index = value % dimension
        sign = 1.0 if (value >> 8) & 1 else -1.0
        vector[index] += sign
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


@dataclass
class RetrievalSignal:
    sequence_scores: dict[tuple[str, ...], float]
    positive_similarity: float
    negative_similarity: float
    margin: float


class ContrastiveRetriever:
    """Small-shot memory contrasting paraphrases by their intent relation sequence."""

    def __init__(self, dimension: int = 512, temperature: float = 0.16) -> None:
        self.dimension = dimension
        self.temperature = temperature
        self.vectors: list[np.ndarray] = []
        self.sequences: list[tuple[str, ...]] = []
        self.questions: list[str] = []

    def fit(self, examples: list[dict]) -> "ContrastiveRetriever":
        self.vectors = [hashed_embedding(x["question"], self.dimension) for x in examples]
        self.sequences = [tuple(x["relation_sequence"]) for x in examples]
        self.questions = [x["question"] for x in examples]
        return self

    def signal(self, question: str) -> RetrievalSignal:
        if not self.vectors:
            return RetrievalSignal({}, 0.0, 0.0, 0.0)
        query = hashed_embedding(question, self.dimension)
        sims = np.asarray(self.vectors) @ query
        grouped: dict[tuple[str, ...], list[float]] = {}
        for sim, sequence in zip(sims.tolist(), self.sequences):
            grouped.setdefault(sequence, []).append(sim)

        # A sequence is represented by its best matching paraphrase (max-pool).
        prototypes = {sequence: max(values) for sequence, values in grouped.items()}
        logits = np.asarray(list(prototypes.values()), dtype=np.float64) / self.temperature
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        sequence_scores = {sequence: float(prob) for sequence, prob in zip(prototypes, probs)}

        best_index = int(np.argmax(sims))
        best_sequence = self.sequences[best_index]
        positive = max(float(sim) for sim, seq in zip(sims, self.sequences) if seq == best_sequence)
        negative_values = [float(sim) for sim, seq in zip(sims, self.sequences) if seq != best_sequence]
        negative = max(negative_values) if negative_values else 0.0
        return RetrievalSignal(sequence_scores, positive, negative, positive - negative)

    def retrieve(self, question: str, k: int = 5) -> list[dict]:
        if not self.vectors:
            return []
        query = hashed_embedding(question, self.dimension)
        sims = np.asarray(self.vectors) @ query
        order = np.argsort(-sims)[:k]
        return [
            {
                "question": self.questions[int(i)],
                "relations": list(self.sequences[int(i)]),
                "similarity": float(sims[int(i)]),
            }
            for i in order
        ]
