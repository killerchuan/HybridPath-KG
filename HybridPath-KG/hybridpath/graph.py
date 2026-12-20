from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Entity:
    id: str
    name: str
    type: str
    description: str = ""


@dataclass(frozen=True)
class Relation:
    name: str
    description: str
    direction: str = "forward"


@dataclass(frozen=True)
class Edge:
    id: str
    source: str
    relation: str
    target: str

    def as_triple(self) -> tuple[str, str, str]:
        return self.source, self.relation, self.target


class KnowledgeGraph:
    """Small directed multi-relational graph with deterministic edge ids."""

    def __init__(self) -> None:
        self.entities: dict[str, Entity] = {}
        self.relations: dict[str, Relation] = {}
        self.edges: list[Edge] = []
        self.out_edges: dict[str, list[Edge]] = defaultdict(list)
        self.in_edges: dict[str, list[Edge]] = defaultdict(list)
        self.by_triple: dict[tuple[str, str, str], Edge] = {}
        self.name_to_id: dict[str, str] = {}
        self._reverse_cache: dict[str, dict[str, int]] = {}

    def add_entity(self, entity: Entity) -> None:
        if entity.id in self.entities:
            raise ValueError(f"duplicate entity: {entity.id}")
        self.entities[entity.id] = entity
        self.name_to_id[entity.name] = entity.id

    def add_relation(self, relation: Relation) -> None:
        if relation.name in self.relations:
            raise ValueError(f"duplicate relation: {relation.name}")
        self.relations[relation.name] = relation

    def add_edge(self, source: str, relation: str, target: str) -> Edge:
        if source not in self.entities or target not in self.entities:
            raise KeyError((source, target))
        if relation not in self.relations:
            raise KeyError(relation)
        triple = (source, relation, target)
        if triple in self.by_triple:
            return self.by_triple[triple]
        edge = Edge(f"e{len(self.edges) + 1:04d}", source, relation, target)
        self.edges.append(edge)
        self.out_edges[source].append(edge)
        self.in_edges[target].append(edge)
        self.by_triple[triple] = edge
        self._reverse_cache.clear()
        return edge

    def resolve(self, value: str) -> str:
        """Accept an entity id or its display name."""
        if value in self.entities:
            return value
        if value in self.name_to_id:
            return self.name_to_id[value]
        raise KeyError(f"unknown entity: {value}")

    def edge(self, edge_id: str) -> Edge:
        return self.edges[int(edge_id[1:]) - 1]

    def traverse(self, start: str, path: Iterable[str]) -> list[str]:
        node = self.resolve(start)
        nodes = [node]
        for edge_id in path:
            edge = self.edge(edge_id)
            if edge.source != node:
                raise ValueError(f"path breaks at {node} -> {edge_id}")
            node = edge.target
            nodes.append(node)
        return nodes

    def path_relations(self, path: Iterable[str]) -> tuple[str, ...]:
        return tuple(self.edge(edge_id).relation for edge_id in path)

    def path_triples(self, path: Iterable[str]) -> list[tuple[str, str, str]]:
        return [self.edge(edge_id).as_triple() for edge_id in path]

    def is_valid_path(self, start: str, target: str, path: Iterable[str], max_hops: int = 4) -> bool:
        try:
            path = tuple(path)
            nodes = self.traverse(start, path)
            return bool(path) and len(path) <= max_hops and nodes[-1] == target and len(set(nodes)) == len(nodes)
        except (KeyError, ValueError, IndexError):
            return False

    def reverse_distances(self, target: str) -> dict[str, int]:
        """Unweighted hop distance from every entity to target."""
        target = self.resolve(target)
        if target in self._reverse_cache:
            return self._reverse_cache[target]
        dist = {target: 0}
        queue: deque[str] = deque([target])
        while queue:
            node = queue.popleft()
            for edge in self.in_edges.get(node, []):
                if edge.source not in dist:
                    dist[edge.source] = dist[node] + 1
                    queue.append(edge.source)
        self._reverse_cache[target] = dist
        return dist

    def verbalize_path(self, start: str, path: Iterable[str]) -> str:
        nodes = self.traverse(start, path)
        pieces = [self.entities[nodes[0]].name]
        for edge_id, node in zip(path, nodes[1:]):
            edge = self.edge(edge_id)
            pieces.append(f"—[{edge.relation}]→ {self.entities[node].name}")
        return " ".join(pieces)

    def stats(self) -> dict:
        types: dict[str, int] = defaultdict(int)
        for entity in self.entities.values():
            types[entity.type] += 1
        return {
            "entities": len(self.entities),
            "relations": len(self.relations),
            "triples": len(self.edges),
            "entity_types": dict(sorted(types.items())),
            "relation_frequencies": {
                name: sum(edge.relation == name for edge in self.edges) for name in self.relations
            },
        }

    def to_dict(self) -> dict:
        return {
            "entities": [asdict(x) for x in self.entities.values()],
            "relations": [asdict(x) for x in self.relations.values()],
            "edges": [asdict(x) for x in self.edges],
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "KnowledgeGraph":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        graph = cls()
        for item in raw["relations"]:
            graph.add_relation(Relation(**item))
        for item in raw["entities"]:
            graph.add_entity(Entity(**item))
        for item in raw["edges"]:
            graph.add_edge(item["source"], item["relation"], item["target"])
        return graph
