from __future__ import annotations

import heapq
import math
import random
import time
from dataclasses import dataclass
from typing import Callable

from .graph import KnowledgeGraph
from .retrieval import RetrievalSignal
from .scoring import PathScorer


@dataclass
class Candidate:
    path: tuple[str, ...]
    score: float
    origin: str
    relations: tuple[str, ...]

    def as_dict(self, graph: KnowledgeGraph, source: str) -> dict:
        return {
            "path": list(self.path),
            "score": self.score,
            "origin": self.origin,
            "relations": list(self.relations),
            "entities": [graph.entities[n].name for n in graph.traverse(source, self.path)],
            "verbalization": graph.verbalize_path(source, self.path),
        }


def astar_search(
    graph: KnowledgeGraph,
    source: str,
    target: str,
    prior: dict[str, float],
    *,
    max_hops: int = 4,
    top_k: int = 8,
    max_expansions: int = 2500,
    semantic_strength: float = 0.78,
    uniform: bool = False,
) -> tuple[list[Candidate], dict]:
    """Enumerate up to top_k least-cost simple paths with weighted A*.

    Edge cost is 1 - lambda * semantic_prior. The hop-distance lower bound is
    scaled by the minimum possible edge cost, making the heuristic admissible
    for the chosen edge-cost range.
    """
    started = time.perf_counter()
    distances = graph.reverse_distances(target)
    if source not in distances:
        return [], {"expanded": 0, "generated": 0, "runtime_ms": 0.0}
    min_edge_cost = 1.0 - semantic_strength

    def edge_cost(relation: str) -> float:
        return 1.0 if uniform else 1.0 - semantic_strength * float(prior.get(relation, 0.0))

    counter = 0
    heap: list[tuple[float, int, float, tuple[str, ...], str]] = [
        (min_edge_cost * distances[source], counter, 0.0, (), source)
    ]
    terminals: list[Candidate] = []
    expanded = 0
    generated = 1
    while heap and expanded < max_expansions and len(terminals) < top_k:
        _, _, cost, path, node = heapq.heappop(heap)
        expanded += 1
        if node == target:
            terminals.append(Candidate(path, -cost, "A*", graph.path_relations(path)))
            continue
        if len(path) >= max_hops:
            continue
        visited = set(graph.traverse(source, path))
        for edge in graph.out_edges.get(node, []):
            if edge.target in visited or edge.target not in distances:
                continue
            if len(path) + 1 + distances[edge.target] > max_hops:
                continue
            new_cost = cost + edge_cost(edge.relation)
            new_path = path + (edge.id,)
            priority = new_cost + min_edge_cost * distances[edge.target]
            counter += 1
            generated += 1
            heapq.heappush(heap, (priority, counter, new_cost, new_path, edge.target))
    return terminals, {
        "expanded": expanded,
        "generated": generated,
        "runtime_ms": (time.perf_counter() - started) * 1000.0,
        "frontier_remaining": len(heap),
    }


class _MCTSNode:
    __slots__ = ("path", "node", "parent", "prior", "children", "visits", "value", "depth")

    def __init__(self, path: tuple[str, ...], node: str, parent: "_MCTSNode | None" = None, prior: float = 1.0) -> None:
        self.path = path
        self.node = node
        self.parent = parent
        self.prior = prior
        self.children: list[_MCTSNode] = []
        self.visits = 0
        self.value = 0.0
        self.depth = len(path)


def mcts_search(
    graph: KnowledgeGraph,
    source: str,
    target: str,
    prior: dict[str, float],
    *,
    max_hops: int = 4,
    simulations: int = 100,
    top_k: int = 8,
    exploration: float = 1.15,
    seed: int = 7,
) -> tuple[list[Candidate], dict]:
    started = time.perf_counter()
    rng = random.Random(seed)
    distances = graph.reverse_distances(target)
    if source not in distances:
        return [], {"simulations": simulations, "tree_nodes": 0, "runtime_ms": 0.0}
    root = _MCTSNode((), source)
    terminal_rewards: dict[tuple[str, ...], float] = {}
    all_nodes = [root]

    def semantic_mean(path: tuple[str, ...]) -> float:
        relations = graph.path_relations(path)
        return sum(float(prior.get(r, 0.5)) for r in relations) / max(1, len(relations))

    def reward(path: tuple[str, ...], reached: bool) -> float:
        if reached:
            return 1.0 + 0.48 * semantic_mean(path) + 0.12 / math.sqrt(max(1, len(path)))
        return 0.0

    def expand(node: _MCTSNode) -> None:
        if node.node == target or node.depth >= max_hops or node.children:
            return
        visited = set(graph.traverse(source, node.path))
        for edge in graph.out_edges.get(node.node, []):
            if edge.target in visited or edge.target not in distances:
                continue
            if node.depth + 1 + distances[edge.target] > max_hops:
                continue
            child = _MCTSNode(node.path + (edge.id,), edge.target, node, float(prior.get(edge.relation, 0.5)))
            node.children.append(child)
            all_nodes.append(child)

    for _ in range(simulations):
        node = root
        # Selection with PUCT.
        while node.children and node.node != target and node.depth < max_hops:
            parent_visits = max(1, node.visits)
            node = max(
                node.children,
                key=lambda c: (c.value / (c.visits + 1e-9))
                + exploration * c.prior * math.sqrt(parent_visits / (1 + c.visits)),
            )
        expand(node)
        if node.children:
            # Weighted rollout policy: semantic prior + progress toward target.
            scored = []
            for child in node.children:
                current_d = distances[node.node]
                next_d = distances[child.node]
                policy = 1.25 * child.prior + 0.9 * (current_d - next_d)
                scored.append((policy, child))
            max_score = max(x[0] for x in scored)
            weights = [math.exp((s - max_score) / 0.38) for s, _ in scored]
            chosen = rng.choices([c for _, c in scored], weights=weights, k=1)[0]
        else:
            chosen = node
        rollout = chosen
        path = rollout.path
        current = rollout.node
        simulation_nodes = [rollout]
        while current != target and len(path) < max_hops:
            visited = set(graph.traverse(source, path))
            options = [
                edge
                for edge in graph.out_edges.get(current, [])
                if edge.target not in visited and edge.target in distances and len(path) + 1 + distances[edge.target] <= max_hops
            ]
            if not options:
                break
            scores = []
            for edge in options:
                scores.append(
                    1.35 * float(prior.get(edge.relation, 0.5))
                    + 0.95 * (distances[current] - distances[edge.target])
                )
            peak = max(scores)
            weights = [math.exp((score - peak) / 0.42) for score in scores]
            edge = rng.choices(options, weights=weights, k=1)[0]
            path = path + (edge.id,)
            current = edge.target
        reached = current == target
        value = reward(path, reached)
        if reached:
            terminal_rewards[path] = max(terminal_rewards.get(path, 0.0), value)
        # Back-propagate through tree nodes touched during this simulation.
        cursor: _MCTSNode | None = rollout
        while cursor is not None:
            cursor.visits += 1
            cursor.value += value
            cursor = cursor.parent
    candidates = [
        Candidate(path, reward_value, "MCTS", graph.path_relations(path))
        for path, reward_value in sorted(terminal_rewards.items(), key=lambda item: -item[1])[:top_k]
    ]
    return candidates, {
        "simulations": simulations,
        "tree_nodes": len(all_nodes),
        "runtime_ms": (time.perf_counter() - started) * 1000.0,
        "terminal_paths": len(terminal_rewards),
    }


def _random_path_between(
    graph: KnowledgeGraph,
    start: str,
    goal: str,
    *,
    min_hops: int = 1,
    max_hops: int = 4,
    rng: random.Random | None = None,
) -> tuple[str, ...] | None:
    rng = rng or random.Random(0)
    found: list[tuple[str, ...]] = []

    def dfs(node: str, path: tuple[str, ...], visited: set[str]) -> None:
        if len(path) > max_hops:
            return
        if node == goal and len(path) >= min_hops:
            found.append(path)
            return
        edges = list(graph.out_edges.get(node, []))
        rng.shuffle(edges)
        for edge in edges:
            if edge.target not in visited and len(path) < max_hops:
                dfs(edge.target, path + (edge.id,), visited | {edge.target})

    dfs(start, (), {start})
    return rng.choice(found) if found else None


def _sample_terminal_paths(
    graph: KnowledgeGraph, source: str, target: str, max_hops: int, rng: random.Random, limit: int = 96
) -> list[tuple[str, ...]]:
    distances = graph.reverse_distances(target)
    output: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()

    def dfs(node: str, path: tuple[str, ...], visited: set[str]) -> None:
        if len(output) >= limit:
            return
        if node == target:
            if path not in seen:
                seen.add(path)
                output.append(path)
            return
        if len(path) >= max_hops:
            return
        edges = [
            edge
            for edge in graph.out_edges.get(node, [])
            if edge.target not in visited and edge.target in distances and len(path) + 1 + distances[edge.target] <= max_hops
        ]
        rng.shuffle(edges)
        for edge in edges:
            dfs(edge.target, path + (edge.id,), visited | {edge.target})

    dfs(source, (), {source})
    return output


def genetic_search(
    graph: KnowledgeGraph,
    source: str,
    target: str,
    prior: dict[str, float],
    retrieval: RetrievalSignal,
    scorer: PathScorer,
    *,
    max_hops: int = 4,
    population_size: int = 24,
    generations: int = 28,
    seed: int = 11,
    top_k: int = 8,
) -> tuple[list[Candidate], dict]:
    """Genetic optimization over valid path individuals.

    Crossover joins two parents at a shared internal entity; mutation replaces a
    contiguous subpath with an alternative graph-supported segment.
    """
    started = time.perf_counter()
    rng = random.Random(seed)
    archive = _sample_terminal_paths(graph, source, target, max_hops, rng, limit=128)
    if not archive:
        return [], {"generations": 0, "population": 0, "runtime_ms": 0.0}

    def fitness(path: tuple[str, ...]) -> float:
        return scorer.score(graph.path_relations(path), prior, retrieval)[0]

    archive.sort(key=fitness, reverse=True)
    population = archive[: min(population_size, len(archive))]
    # Keep diversity if greedy initialization produced too few individuals.
    for path in archive:
        if len(population) >= min(population_size, len(archive)):
            break
        if path not in population:
            population.append(path)
    cache: dict[tuple[str, ...], float] = {p: fitness(p) for p in archive}

    def get_fitness(path: tuple[str, ...]) -> float:
        if path not in cache:
            cache[path] = fitness(path)
        return cache[path]

    def select() -> tuple[str, ...]:
        contestants = rng.sample(population, k=min(3, len(population)))
        return max(contestants, key=get_fitness)

    def crossover(p1: tuple[str, ...], p2: tuple[str, ...]) -> tuple[str, ...]:
        nodes1 = graph.traverse(source, p1)
        nodes2 = graph.traverse(source, p2)
        common = [n for n in nodes1[1:] if n in nodes2[1:]]
        if not common:
            return p1 if get_fitness(p1) >= get_fitness(p2) else p2
        join = rng.choice(common)
        i = nodes1.index(join)
        j = nodes2.index(join)
        child = p1[:i] + p2[j:]
        if len(child) <= max_hops and graph.is_valid_path(source, target, child, max_hops):
            return child
        return p1

    def mutate(path: tuple[str, ...]) -> tuple[str, ...]:
        if len(archive) > 1 and rng.random() < 0.45:
            return rng.choice(archive)
        nodes = graph.traverse(source, path)
        if len(nodes) < 4:
            return path
        # Replace an internal subpath between two anchor nodes.
        i = rng.randrange(0, len(nodes) - 2)
        j = rng.randrange(i + 1, len(nodes))
        max_segment = max_hops - (len(path) - (j - i))
        if max_segment < 1:
            return path
        replacement = _random_path_between(
            graph, nodes[i], nodes[j], min_hops=1, max_hops=max_segment, rng=rng
        )
        if replacement is None:
            return path
        child = path[:i] + replacement + path[j:]
        if len(set(graph.traverse(source, child))) == len(graph.traverse(source, child)) and len(child) <= max_hops:
            return child
        return path

    completed_generations = 0
    for _ in range(generations):
        completed_generations += 1
        population.sort(key=get_fitness, reverse=True)
        next_population = population[:2]
        while len(next_population) < min(population_size, len(archive)):
            child = crossover(select(), select())
            if rng.random() < 0.36:
                child = mutate(child)
            if child not in next_population:
                next_population.append(child)
                if child not in archive:
                    archive.append(child)
                get_fitness(child)
            elif len(next_population) < len(population):
                # Fill with a random archive individual to maintain diversity.
                fill = rng.choice(population)
                if fill not in next_population:
                    next_population.append(fill)
                else:
                    break
        population = next_population
    ranked = sorted(set(archive), key=get_fitness, reverse=True)[:top_k]
    return [
        Candidate(path, get_fitness(path), "GA", graph.path_relations(path)) for path in ranked
    ], {
        "generations": completed_generations,
        "population": len(population),
        "archive_paths": len(archive),
        "fitness_evaluations": len(cache),
        "runtime_ms": (time.perf_counter() - started) * 1000.0,
    }
