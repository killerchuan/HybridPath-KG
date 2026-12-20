from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np

from .benchmark import build_benchmark, build_graph
from .engine import HybridReasoner
from .scoring import FEATURE_NAMES, LogisticCalibrator
from .semantic import QwenSemanticGuide

METHOD_LABELS = {
    "shortest": "最短跳数(A*)",
    "astar_lexical": "A*+词面先验",
    "mcts_lexical": "MCTS+词面先验",
    "ga_lexical": "GA+词面先验",
    "hybrid_fixed_lexical": "混合搜索(固定权重)",
    "hybrid_fixed_lexical_retrieval": "混合+对比检索",
    "hybrid_fixed_llm_no_retrieval": "混合+LLM",
    "hybrid_fixed_llm": "混合+LLM+检索",
    "full": "Full HybridPath",
}


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def fit_calibrator(engine: HybridReasoner, calibration: list[dict], top_k: int = 8) -> tuple[LogisticCalibrator, dict]:
    X: list[list[float]] = []
    y: list[int] = []
    queries_with_candidates = 0
    for record in calibration:
        prior, _, retrieval = engine.prepare(record["question"], use_llm=True)
        rows, _ = engine._pool_from(
            record["source"],
            record["target"],
            prior,
            retrieval,
            engine.fixed_scorer,
            max_hops=4,
            simulations=100,
            top_k=top_k,
            seed=17,
        )
        if rows:
            queries_with_candidates += 1
        for row in rows:
            X.append([row["features"][name] for name in FEATURE_NAMES])
            y.append(int(row["relations"] == record["relation_sequence"]))
    calibrator = LogisticCalibrator().fit(np.asarray(X), np.asarray(y))
    summary = {
        "queries": len(calibration),
        "queries_with_candidates": queries_with_candidates,
        "candidate_paths": len(y),
        "positive_paths": int(sum(y)),
        "negative_paths": int(len(y) - sum(y)),
        "positive_rate": float(sum(y) / len(y)),
        "model": calibrator.info(),
    }
    return calibrator, summary


def evaluate(
    engine: HybridReasoner,
    test: list[dict],
    *,
    top_k: int = 8,
) -> tuple[dict, list[dict]]:
    report: dict[str, dict] = {}
    predictions: list[dict] = []
    for method in HybridReasoner.METHODS:
        hits1 = hits3 = 0
        reciprocal = 0.0
        grounded = 0
        unsupported_facts = 0
        returned_facts = 0
        expansions: list[float] = []
        evaluations: list[float] = []
        runtimes: list[float] = []
        candidate_counts: list[float] = []
        abstained_count = 0
        accepted_correct = 0
        by_schema: dict[str, list[int]] = {}
        for record in test:
            output = engine.reason(
                record["source"],
                record["target"],
                record["question"],
                method,
                top_k=top_k,
                simulations=100,
                seed=17,
            )
            truth = tuple(record["relation_sequence"])
            rank = next(
                (i + 1 for i, candidate in enumerate(output.candidates) if tuple(candidate["relations"]) == truth),
                None,
            )
            top = output.candidates[0] if output.candidates else None
            is_hit = rank == 1
            abstained = bool(output.stats.get("abstained", False))
            abstained_count += int(abstained)
            if not abstained and is_hit:
                accepted_correct += 1
            hits1 += int(is_hit)
            hits3 += int(rank is not None and rank <= 3)
            reciprocal += 1.0 / rank if rank else 0.0
            top_grounded = bool(top and top.get("grounded"))
            grounded += int(top_grounded)
            if top:
                for edge_id in top["path"]:
                    returned_facts += 1
                    try:
                        engine.graph.edge(edge_id)
                    except (KeyError, IndexError, ValueError):
                        unsupported_facts += 1
            expansions.append(float(output.stats.get("expanded_total", 0)))
            evaluations.append(float(output.stats.get("ga_evaluations", 0)))
            runtimes.append(float(output.stats["total_runtime_ms"]))
            candidate_counts.append(float(len(output.candidates)))
            scheme_hits = by_schema.setdefault(record["schema_id"], [0, 0])
            scheme_hits[0] += int(is_hit)
            scheme_hits[1] += 1
            predictions.append(
                {
                    "record_id": record["id"],
                    "schema_id": record["schema_id"],
                    "split": "test",
                    "method": method,
                    "hit1": bool(is_hit),
                    "rank": rank,
                    "truth_relations": list(truth),
                    "top_relations": top["relations"] if top else [],
                    "top_path": top["path"] if top else [],
                    "top_verbalization": top["verbalization"] if top else "",
                    "score": top["score"] if top else None,
                    "probability": top.get("probability") if top else None,
                    "grounded": top_grounded,
                    "abstained": abstained,
                    "runtime_ms": output.stats["total_runtime_ms"],
                    "expanded_total": output.stats.get("expanded_total", 0),
                }
            )
        n = len(test)
        accepted = n - abstained_count
        report[method] = {
            "label": METHOD_LABELS[method],
            "n": n,
            "hits1": hits1 / n,
            "hits3": hits3 / n,
            "mrr": reciprocal / n,
            "grounded_rate": grounded / n,
            "unsupported_fact_rate": unsupported_facts / max(1, returned_facts),
            "intent_misalignment_rate": 1.0 - hits1 / n,
            "avg_expanded": float(np.mean(expansions)),
            "avg_ga_evaluations": float(np.mean(evaluations)),
            "avg_runtime_ms": float(np.mean(runtimes)),
            "median_runtime_ms": float(statistics.median(runtimes)),
            "p95_runtime_ms": percentile(runtimes, 95),
            "avg_candidates": float(np.mean(candidate_counts)),
            "abstention_rate": abstained_count / n,
            "accepted_coverage": accepted / n,
            "selective_accuracy": accepted_correct / accepted if accepted else 0.0,
            "by_schema_hits1": {schema: values[0] / values[1] for schema, values in sorted(by_schema.items())},
        }
    return report, predictions


def llm_diagnostics(cache_path: Path, records: list[dict]) -> dict:
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    exact = covered = 0
    tp = fp = fn = 0
    latencies: list[float] = []
    used_entries: set[str] = set()
    for record in records:
        entry = cache[record["question"]]
        used_entries.add(record["question"])
        predicted = entry["relations"]
        truth = record["relation_sequence"]
        pset, tset = set(predicted), set(truth)
        exact += int(pset == tset)
        covered += int(tset.issubset(pset))
        tp += len(pset & tset)
        fp += len(pset - tset)
        fn += len(tset - pset)
        latencies.append(float(entry["latency_ms"]))
    return {
        "model": "Qwen2.5-0.5B-Instruct",
        "records": len(records),
        "unique_cached_queries": len(used_entries),
        "set_exact_match": exact / len(records),
        "truth_coverage": covered / len(records),
        "relation_precision": tp / max(1, tp + fp),
        "relation_recall": tp / max(1, tp + fn),
        "relation_f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "avg_predicted_relations": (tp + fp) / len(records),
        "mean_latency_ms": float(np.mean(latencies)),
        "median_latency_ms": float(statistics.median(latencies)),
        "p95_latency_ms": percentile(latencies, 95),
    }


def run(root: str | Path) -> dict:
    root = Path(root)
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    graph = build_graph()
    benchmark = build_benchmark(graph)
    train_pool = [r for r in benchmark["records"] if r["split"] == "train"]
    # Deliberately retain only paraphrase patterns 0/1 in retrieval memory.
    # Pattern 2 therefore tests few-shot transfer to an unseen surface form.
    train = [r for r in train_pool if r["template_index"] < 2]
    calibration = [r for r in benchmark["records"] if r["split"] == "calibration"]
    test = [r for r in benchmark["records"] if r["split"] == "test"]
    guide = QwenSemanticGuide(cache_path=results / "llm_cache.json")
    missing = [r["question"] for r in calibration + test if r["question"] not in guide.cache]
    if missing:
        raise RuntimeError(f"LLM cache misses {len(missing)} calibration/test questions")
    base_engine = HybridReasoner(graph, train, llm=guide)
    calibrator, calibration_summary = fit_calibrator(base_engine, calibration)
    (results / "calibrator.json").write_text(json.dumps(calibration_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    engine = HybridReasoner(graph, train, llm=guide, calibrator=calibrator)
    # Warm up caches before timing to report steady-state search latency.
    engine.reason(test[0]["source"], test[0]["target"], test[0]["question"], "full")
    started = time.perf_counter()
    metrics, predictions = evaluate(engine, test)
    elapsed = time.perf_counter() - started
    llm_stats = llm_diagnostics(results / "llm_cache.json", calibration + test)
    # Retrieval-only diagnostic: top posterior sequence under the small-shot memory.
    retrieval_top1 = 0
    for record in test:
        signal = engine.retriever.signal(record["question"])
        best = max(signal.sequence_scores, key=signal.sequence_scores.get)
        retrieval_top1 += int(best == tuple(record["relation_sequence"]))
    output = {
        "benchmark": {
            "name": benchmark["name"],
            "graph": graph.stats(),
            "splits": benchmark["counts"],
            "retrieval_memory_examples": len(train),
            "schemas": len(benchmark["schemas"]),
            "hop_distribution_test": {
                str(h): sum(r["hop_count"] == h for r in test) for h in [2, 3, 4]
            },
        },
        "llm_semantic_planning": llm_stats,
        "retrieval_top1_sequence_accuracy": retrieval_top1 / len(test),
        "calibration": calibration_summary,
        "methods": metrics,
        "evaluation_wall_seconds": elapsed,
    }
    (results / "metrics.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    (results / "predictions_test.json").write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    with (results / "ablation.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "label", "Hits@1", "Hits@3", "MRR", "grounded_rate", "intent_misalignment_rate", "abstention_rate", "accepted_coverage", "selective_accuracy", "avg_expanded", "avg_runtime_ms"])
        for method, row in metrics.items():
            writer.writerow([method, row["label"], row["hits1"], row["hits3"], row["mrr"], row["grounded_rate"], row["intent_misalignment_rate"], row["abstention_rate"], row["accepted_coverage"], row["selective_accuracy"], row["avg_expanded"], row["avg_runtime_ms"]])
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    result = run(args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
