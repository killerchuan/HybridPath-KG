from __future__ import annotations

import argparse
import json
from pathlib import Path

from .engine import HybridReasoner
from .experiments import run as run_experiments
from .service import ReasoningService
from .web import main as web_main

ROOT = Path(__file__).resolve().parents[1]


def print_result(result: dict) -> None:
    print(f"\n问题：{result['question']}")
    print(f"实体：{result['source_name']} → {result['target_name']}    方法：{result.get('executed_method', result['method'])}")
    if result.get("warning"):
        print("提示：" + result["warning"])
    candidates = result.get("candidates", [])
    if not candidates:
        print("未找到长度限制内的图谱路径。")
        return
    top = candidates[0]
    print("\n最佳证据路径：")
    print("  " + top["verbalization"])
    print("  关系序列：" + " → ".join(top["relations"]))
    print("  候选来源：" + ", ".join(top.get("origins", [])))
    if "probability" in top:
        print(f"  校准置信度：{top['probability']:.4f}")
    print("\n候选排序：")
    for i, row in enumerate(candidates[:5], 1):
        probability = f" p={row['probability']:.3f}" if "probability" in row else ""
        print(f"  {i}. [{row['score']:+.4f}{probability}] {row['verbalization']}")
    stats = result.get("stats", {})
    if stats.get("abstained"):
        print("\n⚠ 置信度低于拒答阈值，建议人工复核；系统已保留证据路径便于核验。")
    print("\n轨迹摘要：")
    for key in ["astar", "mcts", "ga"]:
        if key in stats:
            print(f"  {key}: {json.dumps(stats[key], ensure_ascii=False)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hybridpath", description="HybridPath-KG 混合知识图谱推理")
    parser.add_argument("--root", default=str(ROOT))
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("reason", help="回答一条查询并展示证据路径")
    run_p.add_argument("--source", required=True, help="源实体名称或 id")
    run_p.add_argument("--target", required=True, help="目标实体名称或 id")
    run_p.add_argument("--question", required=True)
    run_p.add_argument("--method", default="full", choices=HybridReasoner.METHODS)
    run_p.add_argument("--hops", type=int, default=4)
    run_p.add_argument("--simulations", type=int, default=100)
    ex_p = sub.add_parser("example", help="运行一个基准测试示例")
    ex_p.add_argument("id", nargs="?", default="S04-TE01")
    ex_p.add_argument("--method", default="full", choices=HybridReasoner.METHODS)
    sub.add_parser("stats", help="显示图谱与离线指标")
    sub.add_parser("evaluate", help="重新运行全部对比与消融实验")
    web_p = sub.add_parser("web", help="启动网页工作台")
    web_p.add_argument("--host", default="127.0.0.1")
    web_p.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "web":
        web_main(args.root, args.host, args.port)
        return
    service = ReasoningService(args.root)
    if args.command == "stats":
        print(json.dumps(service.health(), ensure_ascii=False, indent=2))
    elif args.command == "evaluate":
        metrics = run_experiments(args.root)
        print(f"实验完成，已写入 {Path(args.root) / 'results'}")
        for method, row in metrics["methods"].items():
            print(f"{row['label']:<24} Hits@1={row['hits1']:.2%}  MRR={row['mrr']:.4f}")
    elif args.command == "example":
        record = next(r for r in service.test if r["id"].lower() == args.id.lower())
        payload = {
            "source": record["source"], "target": record["target"], "question": record["question"],
            "method": args.method, "max_hops": 4, "simulations": 100,
        }
        print_result(service.reason(payload))
    elif args.command == "reason":
        print_result(service.reason({"source": args.source, "target": args.target, "question": args.question, "method": args.method, "max_hops": args.hops, "simulations": args.simulations}))


if __name__ == "__main__":
    main()
