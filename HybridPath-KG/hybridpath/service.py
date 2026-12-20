from __future__ import annotations

import json
from pathlib import Path

from .benchmark import build_benchmark, build_graph, save_graph_and_benchmark
from .engine import HybridReasoner
from .graph import KnowledgeGraph
from .scoring import LogisticCalibrator
from .semantic import QwenSemanticGuide


class ReasoningService:
    """Application-facing facade shared by the CLI and HTTP server."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        data_dir = self.root / "data"
        graph_path = data_dir / "agripath_kg.json"
        benchmark_path = data_dir / "benchmark.json"
        if not graph_path.exists() or not benchmark_path.exists():
            graph, benchmark = save_graph_and_benchmark(data_dir)
        else:
            graph = KnowledgeGraph.load(graph_path)
            benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
        self.graph = graph
        self.benchmark = benchmark
        self.train_pool = [r for r in benchmark["records"] if r["split"] == "train"]
        self.train_memory = [r for r in self.train_pool if r["template_index"] < 2]
        self.calibration = [r for r in benchmark["records"] if r["split"] == "calibration"]
        self.test = [r for r in benchmark["records"] if r["split"] == "test"]
        self.guide = QwenSemanticGuide(cache_path=self.root / "results" / "llm_cache.json")
        calibrator = None
        calibrator_path = self.root / "results" / "calibrator.json"
        if calibrator_path.exists():
            info = json.loads(calibrator_path.read_text(encoding="utf-8"))
            calibrator = LogisticCalibrator.from_info(info["model"])
        self.engine = HybridReasoner(self.graph, self.train_memory, llm=self.guide, calibrator=calibrator)
        self.lexical_engine = HybridReasoner(self.graph, self.train_memory, llm=None, calibrator=None)

    def examples(self, limit: int = 8) -> list[dict]:
        wanted = ["S01-TE01", "S04-TE01", "S06-TE01", "S08-TE01", "S11-TE01", "S12-TE01"]
        records = [r for rid in wanted for r in self.test if r["id"] == rid]
        if len(records) < limit:
            records += [r for r in self.test if r not in records][: limit - len(records)]
        return [
            {
                "id": r["id"],
                "source": self.graph.entities[r["source"]].name,
                "target": self.graph.entities[r["target"]].name,
                "question": r["question"],
                "schema_id": r["schema_id"],
                "hop_count": r["hop_count"],
                "expected_relations": r["relation_sequence"],
            }
            for r in records[:limit]
        ]

    def reason(self, payload: dict) -> dict:
        method = payload.get("method", "full")
        if method not in HybridReasoner.METHODS or method in {"shortest"}:
            method = "full" if method not in HybridReasoner.METHODS else method
        source = self.graph.resolve(str(payload["source"]).strip())
        target = self.graph.resolve(str(payload["target"]).strip())
        question = str(payload["question"]).strip()
        max_hops = max(1, min(4, int(payload.get("max_hops", 4))))
        simulations = max(20, min(300, int(payload.get("simulations", 100))))
        warning = None
        engine = self.engine
        requested = method
        if method in {"full", "hybrid_fixed_llm", "hybrid_fixed_llm_no_retrieval"}:
            cached = question in self.guide.cache
            model_available = self.guide.model_path.exists()
            if not cached and not model_available:
                method = "hybrid_fixed_lexical_retrieval"
                engine = self.lexical_engine
                warning = "该问题未命中缓存且未配置本地 Qwen 模型，已自动降级为词面先验+对比检索。"
        output = engine.reason(
            source,
            target,
            question,
            method,
            max_hops=max_hops,
            simulations=simulations,
            top_k=8,
            seed=17,
        )
        result = output.as_dict()
        result.update(
            {
                "requested_method": requested,
                "executed_method": method,
                "warning": warning,
                "source_name": self.graph.entities[source].name,
                "target_name": self.graph.entities[target].name,
                "graph_stats": self.graph.stats(),
                "llm_backend": "Qwen2.5-0.5B-Instruct (cached)" if question in self.guide.cache else "lexical fallback",
            }
        )
        return result

    def health(self) -> dict:
        metrics_path = self.root / "results" / "metrics.json"
        full = None
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            full = metrics["methods"]["full"]
        return {
            "status": "ok",
            "service": "HybridPath-KG",
            "graph": self.graph.stats(),
            "llm_cache_entries": len(self.guide.cache),
            "calibrated": self.engine.calibrated_scorer is not None,
            "full_method": None if full is None else {"hits1": full["hits1"], "mrr": full["mrr"], "selective_accuracy": full["selective_accuracy"]},
        }
