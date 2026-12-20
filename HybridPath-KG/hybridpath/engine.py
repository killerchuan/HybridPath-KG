from __future__ import annotations

import time
from dataclasses import dataclass

from .graph import KnowledgeGraph
from .retrieval import ContrastiveRetriever, RetrievalSignal
from .scoring import CalibratedPathScorer, LogisticCalibrator, PathScorer
from .search import Candidate, astar_search, genetic_search, mcts_search
from .semantic import (
    FusedSemanticGuide,
    LexicalSemanticGuide,
    RELATION_NAMES,
    SemanticGuide,
    uniform_prior,
)


def empty_retrieval() -> RetrievalSignal:
    return RetrievalSignal({}, 0.0, 0.0, 0.0)


@dataclass
class ReasoningOutput:
    method: str
    source: str
    target: str
    question: str
    prior: dict[str, float]
    candidates: list[dict]
    stats: dict
    retrieval: dict
    calibration: dict

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "source": self.source,
            "target": self.target,
            "question": self.question,
            "prior": self.prior,
            "candidates": self.candidates,
            "stats": self.stats,
            "retrieval": self.retrieval,
            "calibration": self.calibration,
        }


class HybridReasoner:
    """Orchestrates semantic guidance, retrieval memory, search, and calibration."""

    METHODS = [
        "shortest",
        "astar_lexical",
        "mcts_lexical",
        "ga_lexical",
        "hybrid_fixed_lexical",
        "hybrid_fixed_lexical_retrieval",
        "hybrid_fixed_llm_no_retrieval",
        "hybrid_fixed_llm",
        "full",
    ]

    def __init__(
        self,
        graph: KnowledgeGraph,
        train_examples: list[dict],
        *,
        llm: SemanticGuide | None = None,
        calibrator: LogisticCalibrator | None = None,
        llm_weight: float = 0.72,
    ) -> None:
        self.graph = graph
        self.lexical = LexicalSemanticGuide()
        self.retriever = ContrastiveRetriever().fit(train_examples)
        self.llm = llm
        self.fused = FusedSemanticGuide(llm, self.lexical, llm_weight) if llm is not None else None
        self.fixed_scorer = PathScorer()
        self.calibrator = calibrator
        self.calibrated_scorer = calibrator.as_scorer() if calibrator is not None else None

    def prepare(self, question: str, *, use_llm: bool = False) -> tuple[dict[str, float], dict[str, float], RetrievalSignal]:
        lexical = self.lexical.score_relations(question)
        if use_llm and self.fused is not None:
            fused = self.fused.score_relations(question)
            llm_scores = dict(self.fused.last_llm)
        else:
            fused = lexical
            llm_scores = {name: 0.0 for name in RELATION_NAMES}
        signal = self.retriever.signal(question)
        return fused, lexical, signal

    def _pool_from(
        self,
        source: str,
        target: str,
        prior: dict[str, float],
        retrieval: RetrievalSignal,
        scorer: PathScorer,
        *,
        max_hops: int,
        simulations: int,
        top_k: int,
        seed: int,
    ) -> tuple[list[dict], dict]:
        started = time.perf_counter()
        astar, astar_stats = astar_search(
            self.graph, source, target, prior, max_hops=max_hops, top_k=top_k
        )
        mcts, mcts_stats = mcts_search(
            self.graph,
            source,
            target,
            prior,
            max_hops=max_hops,
            simulations=simulations,
            top_k=top_k,
            seed=seed,
        )
        ga, ga_stats = genetic_search(
            self.graph,
            source,
            target,
            prior,
            retrieval,
            scorer,
            max_hops=max_hops,
            top_k=top_k,
            seed=seed + 101,
        )
        origins: dict[tuple[str, ...], set[str]] = {}
        for candidate in astar + mcts + ga:
            origins.setdefault(candidate.path, set()).add(candidate.origin)
        rows = []
        for path, found_by in origins.items():
            relations = self.graph.path_relations(path)
            score, features = scorer.score(relations, prior, retrieval)
            rows.append(
                {
                    "path": list(path),
                    "relations": list(relations),
                    "score": float(score),
                    "features": features,
                    "origins": sorted(found_by),
                    "verbalization": self.graph.verbalize_path(source, path),
                    "entities": [self.graph.entities[n].name for n in self.graph.traverse(source, path)],
                    "grounded": self.graph.is_valid_path(source, target, path, max_hops),
                }
            )
        rows.sort(key=lambda x: (-x["score"], x["path"]))
        stats = {
            "runtime_ms": (time.perf_counter() - started) * 1000.0,
            "astar": astar_stats,
            "mcts": mcts_stats,
            "ga": ga_stats,
            "pool_size": len(rows),
            "expanded_total": astar_stats.get("expanded", 0) + mcts_stats.get("tree_nodes", 0),
            "ga_evaluations": ga_stats.get("fitness_evaluations", 0),
        }
        return rows, stats

    def reason(
        self,
        source: str,
        target: str,
        question: str,
        method: str = "full",
        *,
        max_hops: int = 4,
        simulations: int = 100,
        top_k: int = 8,
        seed: int = 17,
    ) -> ReasoningOutput:
        if method not in self.METHODS:
            raise ValueError(f"unknown method: {method}")
        started = time.perf_counter()
        source = self.graph.resolve(source)
        target = self.graph.resolve(target)
        used_llm = method in {"hybrid_fixed_llm_no_retrieval", "hybrid_fixed_llm", "full"}
        fused, lexical, retrieval = self.prepare(question, use_llm=used_llm)
        prior = fused if used_llm else lexical
        zero = empty_retrieval()
        calibration_info: dict = {}
        rows: list[dict]
        stats: dict

        if method == "shortest":
            candidates, st = astar_search(
                self.graph, source, target, uniform_prior(), max_hops=max_hops, top_k=top_k, uniform=True
            )
            rows = [
                {
                    "path": list(c.path),
                    "relations": list(c.relations),
                    "score": float(c.score),
                    "features": {},
                    "origins": ["A*(uniform)"],
                    "verbalization": self.graph.verbalize_path(source, c.path),
                    "entities": [self.graph.entities[n].name for n in self.graph.traverse(source, c.path)],
                    "grounded": True,
                }
                for c in candidates
            ]
            stats = {"runtime_ms": (time.perf_counter() - started) * 1000.0, "astar": st, "expanded_total": st["expanded"]}
        elif method == "astar_lexical":
            candidates, st = astar_search(self.graph, source, target, prior, max_hops=max_hops, top_k=top_k)
            rows = [
                {
                    "path": list(c.path), "relations": list(c.relations), "score": float(c.score),
                    "features": {}, "origins": ["A*"], "verbalization": self.graph.verbalize_path(source, c.path),
                    "entities": [self.graph.entities[n].name for n in self.graph.traverse(source, c.path)], "grounded": True,
                }
                for c in candidates
            ]
            stats = {"runtime_ms": (time.perf_counter() - started) * 1000.0, "astar": st, "expanded_total": st["expanded"]}
        elif method == "mcts_lexical":
            candidates, st = mcts_search(
                self.graph, source, target, prior, max_hops=max_hops, simulations=simulations, top_k=top_k, seed=seed
            )
            rows = [
                {
                    "path": list(c.path), "relations": list(c.relations), "score": float(c.score),
                    "features": {}, "origins": ["MCTS"], "verbalization": self.graph.verbalize_path(source, c.path),
                    "entities": [self.graph.entities[n].name for n in self.graph.traverse(source, c.path)], "grounded": True,
                }
                for c in candidates
            ]
            stats = {"runtime_ms": (time.perf_counter() - started) * 1000.0, "mcts": st, "expanded_total": st.get("tree_nodes", 0)}
        elif method == "ga_lexical":
            candidates, st = genetic_search(
                self.graph, source, target, prior, zero, self.fixed_scorer, max_hops=max_hops, seed=seed, top_k=top_k
            )
            rows = [
                {
                    "path": list(c.path), "relations": list(c.relations), "score": float(c.score),
                    "features": {}, "origins": ["GA"], "verbalization": self.graph.verbalize_path(source, c.path),
                    "entities": [self.graph.entities[n].name for n in self.graph.traverse(source, c.path)], "grounded": True,
                }
                for c in candidates
            ]
            stats = {"runtime_ms": (time.perf_counter() - started) * 1000.0, "ga": st, "expanded_total": 0, "ga_evaluations": st.get("fitness_evaluations", 0)}
        elif method == "hybrid_fixed_lexical":
            rows, stats = self._pool_from(
                source, target, prior, zero, self.fixed_scorer,
                max_hops=max_hops, simulations=simulations, top_k=top_k, seed=seed,
            )
        elif method == "hybrid_fixed_lexical_retrieval":
            rows, stats = self._pool_from(
                source, target, prior, retrieval, self.fixed_scorer,
                max_hops=max_hops, simulations=simulations, top_k=top_k, seed=seed,
            )
        elif method == "hybrid_fixed_llm_no_retrieval":
            rows, stats = self._pool_from(
                source, target, prior, zero, self.fixed_scorer,
                max_hops=max_hops, simulations=simulations, top_k=top_k, seed=seed,
            )
        elif method == "hybrid_fixed_llm":
            rows, stats = self._pool_from(
                source, target, prior, retrieval, self.fixed_scorer,
                max_hops=max_hops, simulations=simulations, top_k=top_k, seed=seed,
            )
        else:  # full
            if self.calibrated_scorer is None:
                raise RuntimeError("full method requires a fitted LogisticCalibrator")
            rows, stats = self._pool_from(
                source, target, prior, retrieval, self.calibrated_scorer,
                max_hops=max_hops, simulations=simulations, top_k=top_k, seed=seed,
            )
            calibration_info = self.calibrator.info()
            stats["calibration_ms"] = 0.0
            for row in rows:
                row["probability"] = self.calibrator.predict_proba(row["features"])
            # A deliberately conservative acceptance cutoff: ambiguous queries
            # are retained with evidence but marked for review instead of being
            # presented as high-confidence answers.
            threshold = 0.45
            stats["abstention_threshold"] = threshold
            stats["abstained"] = bool(rows and rows[0]["probability"] < threshold)
        stats["total_runtime_ms"] = (time.perf_counter() - started) * 1000.0
        stats["llm_used"] = used_llm
        return ReasoningOutput(
            method=method,
            source=source,
            target=target,
            question=question,
            prior=prior,
            candidates=rows[: max(top_k, 1)],
            stats=stats,
            retrieval={
                "positive_similarity": retrieval.positive_similarity,
                "negative_similarity": retrieval.negative_similarity,
                "margin": retrieval.margin,
                "best_sequences": [
                    {"relations": list(seq), "posterior": score}
                    for seq, score in sorted(retrieval.sequence_scores.items(), key=lambda item: -item[1])[:3]
                ],
            },
            calibration=calibration_info,
        )
