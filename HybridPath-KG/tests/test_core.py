from __future__ import annotations

import json
import unittest
from pathlib import Path

from hybridpath.benchmark import build_benchmark, build_graph
from hybridpath.engine import HybridReasoner
from hybridpath.scoring import FEATURE_NAMES, LogisticCalibrator
from hybridpath.semantic import QwenSemanticGuide
from hybridpath.service import ReasoningService

ROOT = Path(__file__).resolve().parents[1]


class HybridPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.graph = build_graph()
        cls.benchmark = build_benchmark(cls.graph)
        cls.train = [r for r in cls.benchmark["records"] if r["split"] == "train" and r["template_index"] < 2]
        cls.test = [r for r in cls.benchmark["records"] if r["split"] == "test"]

    def test_graph_scale(self) -> None:
        stats = self.graph.stats()
        self.assertEqual(stats["entities"], 164)
        self.assertEqual(stats["relations"], 8)
        self.assertEqual(stats["triples"], 606)

    def test_every_ground_truth_path_is_valid(self) -> None:
        for record in self.benchmark["records"]:
            self.assertTrue(
                self.graph.is_valid_path(record["source"], record["target"], record["path"], 4),
                record["id"],
            )
            self.assertEqual(self.graph.path_relations(record["path"]), tuple(record["relation_sequence"]))

    def test_search_and_rerank_are_grounded(self) -> None:
        service = ReasoningService(ROOT)
        for record_id in ["S04-TE01", "S08-TE01", "S12-TE01"]:
            record = next(r for r in self.test if r["id"] == record_id)
            result = service.reason(
                {"source": record["source"], "target": record["target"], "question": record["question"], "method": "full"}
            )
            self.assertTrue(result["candidates"])
            top = result["candidates"][0]
            self.assertTrue(top["grounded"])
            self.assertGreater(top["probability"], 0.0)
            self.assertLessEqual(top["probability"], 1.0)

    def test_full_method_returns_expected_relations(self) -> None:
        service = ReasoningService(ROOT)
        hits = 0
        for record in self.test[:20]:
            result = service.reason(
                {"source": record["source"], "target": record["target"], "question": record["question"], "method": "full"}
            )
            hits += int(result["candidates"][0]["relations"] == record["relation_sequence"])
        self.assertGreaterEqual(hits, 19)

    def test_calibrator_roundtrip(self) -> None:
        info = json.loads((ROOT / "results" / "calibrator.json").read_text(encoding="utf-8"))
        calibrator = LogisticCalibrator.from_info(info["model"])
        self.assertEqual(len(calibrator.w), len(FEATURE_NAMES))
        self.assertAlmostEqual(sum(calibrator.w), sum(info["model"]["weights"].values()), places=10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
