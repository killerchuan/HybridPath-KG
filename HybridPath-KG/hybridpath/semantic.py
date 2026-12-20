from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Protocol

RELATION_NAMES = [
    "易感病害", "典型症状", "高发条件", "推荐药剂",
    "药剂类别", "传播媒介", "危害作物", "适宜环境",
]

RELATION_GLOSS = {
    "易感病害": "作物容易感染的病害",
    "典型症状": "病害表现出的症状、病斑、霉层或萎蔫等异常表现",
    "高发条件": "病害容易发生的天气和环境条件",
    "推荐药剂": "防治病害推荐使用的农药或药剂",
    "药剂类别": "药剂所属的有效成分类别或种类",
    "传播媒介": "传播病害的昆虫、害虫或介体",
    "危害作物": "害虫侵染、取食或危害的农作物",
    "适宜环境": "害虫容易繁殖或暴发的适宜环境条件",
}

LEXICAL_CUES = {
    "易感病害": ["易感", "容易感染", "感染了", "感染哪些", "发生哪些病害", "可能发生", "的病害", "感染病害"],
    "典型症状": ["典型症状", "症状", "表现", "病斑", "霉层", "萎蔫"],
    "高发条件": ["高发条件", "环境条件", "哪些环境", "容易发生", "促使", "与哪些", "哪些高发"],
    "推荐药剂": ["推荐使用", "推荐防治", "推荐药剂", "推荐用", "防治药剂", "用什么药", "用药", "药剂", "需用"],
    "药剂类别": ["药剂类别", "哪些类别", "什么类别", "哪一类", "哪类", "归为", "归入", "属于", "所属"],
    "传播媒介": ["传播媒介", "媒介", "传播", "扩散", "介体"],
    "危害作物": ["危害作物", "所危害", "危害哪些", "危害的作物", "受害作物", "危害对象", "害虫"],
    "适宜环境": ["适宜环境", "适宜发生", "适宜繁殖", "害虫适宜"],
}


class SemanticGuide(Protocol):
    def score_relations(self, question: str) -> dict[str, float]: ...


def normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    lo = min(scores.values())
    hi = max(scores.values())
    if hi <= lo:
        return {key: 0.5 for key in scores}
    return {key: (value - lo) / (hi - lo) for key, value in scores.items()}


class LexicalSemanticGuide:
    """Deterministic fallback used by tests and when no local LLM is configured."""

    def score_relations(self, question: str) -> dict[str, float]:
        raw: dict[str, float] = {}
        for relation in RELATION_NAMES:
            score = 0.0
            for cue in LEXICAL_CUES[relation]:
                # Longer phrases are more specific and receive modestly larger weight.
                if cue in question:
                    score += 1.0 + 0.12 * max(0, len(cue) - 2)
            raw[relation] = score
        maximum = max(raw.values()) or 1.0
        # Keep a small floor for relations with no surface cue.
        return {relation: 0.06 + 0.94 * value / maximum for relation, value in raw.items()}


class QwenSemanticGuide:
    """Local Qwen2.5-0.5B-Instruct planner with persistent response cache.

    The model reads the question and chooses the relations it believes are needed.
    Its ordered list is converted into an unordered soft prior because graph search
    enforces the actual traversal order. This avoids over-trusting token order from
    a small generator while still using its semantic/linguistic knowledge.
    """

    def __init__(
        self,
        model_path: str | os.PathLike | None = None,
        cache_path: str | os.PathLike | None = None,
        *,
        max_new_tokens: int = 24,
        threads: int = 16,
    ) -> None:
        self.model_path = Path(model_path or os.environ.get("HYBRIDPATH_LLM_PATH", "models/Qwen2.5-0.5B-Instruct"))
        self.cache_path = Path(cache_path) if cache_path else None
        self.max_new_tokens = max_new_tokens
        self.threads = threads
        self._model = None
        self._tokenizer = None
        self.cache: dict[str, dict] = {}
        self.new_calls = 0
        if self.cache_path and self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    def _system_prompt(self) -> str:
        catalogue = "；".join(f"{r}（{RELATION_GLOSS[r]}）" for r in RELATION_NAMES)
        return (
            "你是严谨的知识图谱关系规划器。候选关系只有："
            + catalogue
            + "。请把问题拆成到达答案真正需要的图上关系，不要输出候选表，不要解释，不要创造新关系。"
            "只按语义相关程度写出需要的关系，用“>”连接。\n"
            "示例：\n"
            "问题：番茄容易感染哪些病害，这些病害推荐使用什么药剂？\n答案：易感病害>推荐药剂\n"
            "问题：小麦的易感病害会出现哪些症状表现？\n答案：易感病害>典型症状\n"
            "问题：玉米的易感病害通常与哪些高发条件有关？\n答案：易感病害>高发条件\n"
            "问题：防治水稻稻瘟病的推荐药剂属于哪些类别？\n答案：推荐药剂>药剂类别\n"
            "问题：哪种媒介传播水稻条纹叶枯病，它危害哪些作物？\n答案：传播媒介>危害作物\n"
            "问题：稻飞虱危害的作物容易感染病害，推荐使用什么药剂？\n答案：危害作物>易感病害>推荐药剂\n"
            "问题：灰飞虱危害作物的易感病害可出现哪些症状？\n答案：危害作物>易感病害>典型症状\n"
            "问题：稻飞虱危害作物的易感病害推荐药剂属于哪些类别？\n答案：危害作物>易感病害>推荐药剂>药剂类别\n"
        )

    def _load(self) -> None:
        if self._model is not None:
            return
        # Imports are intentionally lazy: the lightweight service works without torch.
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(self.threads)
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), local_files_only=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            str(self.model_path), local_files_only=True, torch_dtype=torch.float32
        )
        self._model.eval()

    def _generate(self, question: str) -> tuple[str, float]:
        import torch

        self._load()
        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": f"问题：{question}\n答案："},
        ]
        text = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tokenizer([text], return_tensors="pt")
        started = time.perf_counter()
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_k=None,
                top_p=None,
                pad_token_id=self._tokenizer.eos_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip(), elapsed_ms

    @staticmethod
    def _parse(raw: str) -> list[str]:
        found: list[tuple[int, str]] = []
        for relation in RELATION_NAMES:
            position = raw.find(relation)
            if position >= 0:
                found.append((position, relation))
        found.sort()
        return [relation for _, relation in found]

    def score_relations(self, question: str) -> dict[str, float]:
        if question in self.cache:
            ordered = self.cache[question]["relations"]
        else:
            raw, elapsed_ms = self._generate(question)
            ordered = self._parse(raw)
            self.new_calls += 1
            entry = {"relations": ordered, "raw": raw, "latency_ms": elapsed_ms}
            self.cache[question] = entry
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2), encoding="utf-8")
        # A fused prior needs dense values in [0, 1]. Relations mentioned by Qwen
        # receive high scores; unmentioned ones retain a small semantic floor.
        scores = {relation: 0.08 for relation in RELATION_NAMES}
        for rank, relation in enumerate(ordered):
            scores[relation] = max(0.68, 0.98 - 0.07 * rank)
        return scores

    def info(self) -> dict:
        return {
            "backend": "Qwen2.5-0.5B-Instruct",
            "model_path": str(self.model_path),
            "cache_entries": len(self.cache),
            "new_calls_this_process": self.new_calls,
        }


class FusedSemanticGuide:
    """Blend the local LLM prior with interpretable lexical evidence."""

    def __init__(self, llm: SemanticGuide, lexical: LexicalSemanticGuide | None = None, llm_weight: float = 0.72) -> None:
        self.llm = llm
        self.lexical = lexical or LexicalSemanticGuide()
        self.llm_weight = llm_weight
        self.last_llm: dict[str, float] = {}
        self.last_lexical: dict[str, float] = {}

    def score_relations(self, question: str) -> dict[str, float]:
        self.last_llm = self.llm.score_relations(question)
        self.last_lexical = self.lexical.score_relations(question)
        fused = {
            relation: self.llm_weight * self.last_llm[relation] + (1.0 - self.llm_weight) * self.last_lexical[relation]
            for relation in RELATION_NAMES
        }
        return normalize_scores(fused)


def uniform_prior() -> dict[str, float]:
    return {relation: 0.5 for relation in RELATION_NAMES}
