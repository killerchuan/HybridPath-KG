from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from .graph import Entity, KnowledgeGraph, Relation

SEED = 20261220

# ---------------------------------------------------------------------------
# Controlled domain vocabulary. All triples are generated for this benchmark;
# they are not agronomic advice or claims about real-world pesticide efficacy.
# ---------------------------------------------------------------------------
CROP_DISEASES: dict[str, list[str]] = {
    "水稻": ["稻瘟病", "水稻纹枯病", "水稻条纹叶枯病"],
    "小麦": ["小麦锈病", "小麦赤霉病", "小麦丛矮病"],
    "玉米": ["玉米大斑病", "玉米小斑病", "玉米粗缩病"],
    "番茄": ["番茄晚疫病", "番茄早疫病", "番茄黄化曲叶病毒病"],
    "黄瓜": ["黄瓜霜霉病", "黄瓜白粉病", "黄瓜枯萎病"],
    "辣椒": ["辣椒疫病", "辣椒炭疽病", "辣椒病毒病"],
    "柑橘": ["柑橘溃疡病", "柑橘黄龙病", "柑橘炭疽病"],
    "茶树": ["茶饼病", "茶炭疽病", "茶轮斑病"],
    "油菜": ["油菜菌核病", "油菜霜霉病", "油菜黑胫病"],
    "马铃薯": ["马铃薯晚疫病", "马铃薯早疫病", "马铃薯环腐病"],
    "大豆": ["大豆锈病", "大豆炭疽病", "大豆根腐病"],
    "草莓": ["草莓白粉病", "草莓灰霉病", "草莓炭疽病"],
}

SYMPTOMS = [
    "叶片黄化", "褐色斑点", "水渍状病斑", "灰白色霉层", "黑色霉层", "白色粉状霉层",
    "叶片卷曲", "植株萎蔫", "根系腐烂", "果实软腐", "果实轮纹斑", "茎秆褐变",
    "叶缘焦枯", "叶片穿孔", "叶脉间褪绿", "生长矮化", "分蘖增多", "穗颈褐变",
    "籽粒变色", "流胶溃疡", "叶片疱疹状突起", "整株枯死", "落花落果", "果实畸形",
]

CONDITIONS = [
    "高温高湿", "低温阴雨", "氮肥过量", "种植过密", "通风不良", "田间积水",
    "土壤偏酸", "连续重茬", "温暖潮湿", "光照不足", "伤口较多", "湿度骤变",
]

PESTICIDE_CLASSES: list[tuple[str, str]] = [
    ("三环唑", "三唑类"), ("稻瘟灵", "杂环类"), ("井冈霉素", "农用抗生素类"),
    ("噻呋酰胺", "噻唑酰胺类"), ("叶枯唑", "杂环类"), ("春雷霉素", "农用抗生素类"),
    ("中生菌素", "农用抗生素类"), ("噻菌铜", "有机铜类"), ("苯醚甲环唑", "三唑类"),
    ("戊唑醇", "三唑类"), ("吡唑醚菌酯", "甲氧基丙烯酸酯类"), ("嘧菌酯", "甲氧基丙烯酸酯类"),
    ("烯酰吗啉", "酰胺类"), ("霜脲氰", "其他类"), ("甲霜灵", "酰胺类"),
    ("代森锰锌", "二硫代氨基甲酸酯类"), ("丙森锌", "二硫代氨基甲酸酯类"), ("百菌清", "取代苯类"),
    ("异菌脲", "二甲酰亚胺类"), ("腐霉利", "二甲酰亚胺类"), ("乙烯菌核利", "二甲酰亚胺类"),
    ("多菌灵", "苯并咪唑类"), ("甲基硫菌灵", "苯并咪唑类"), ("噻霉酮", "杂环类"),
    ("氟硅唑", "三唑类"), ("咪鲜胺", "咪唑类"), ("咯菌腈", "吡咯类"),
    ("啶酰菌胺", "琥珀酸脱氢酶抑制剂类"), ("氟啶胺", "吡啶胺类"), ("辛菌胺", "其他类"),
    ("吡虫啉", "新烟碱类"), ("噻嗪酮", "昆虫生长调节剂类"), ("烯啶虫胺", "新烟碱类"),
    ("啶虫脒", "新烟碱类"), ("高效氯氟氰菊酯", "拟除虫菊酯类"), ("阿维菌素", "生物源杀虫剂"),
    ("乙基多杀菌素", "生物源杀虫剂"), ("螺虫乙酯", "昆虫生长调节剂类"), ("氟啶虫胺腈", "亚砜亚胺类"),
    ("苏云金杆菌", "微生物源杀虫剂"),
]

VECTOR_DISEASES: dict[str, str] = {
    "水稻条纹叶枯病": "灰飞虱",
    "小麦丛矮病": "灰飞虱",
    "玉米粗缩病": "灰飞虱",
    "番茄黄化曲叶病毒病": "烟粉虱",
    "柑橘黄龙病": "柑橘木虱",
}

PEST_HOSTS: dict[str, list[str]] = {
    "灰飞虱": ["水稻", "小麦", "玉米"],
    "烟粉虱": ["番茄", "黄瓜", "辣椒"],
    "柑橘木虱": ["柑橘"],
    "稻纵卷叶螟": ["水稻"],
    "二化螟": ["水稻"],
    "小麦蚜虫": ["小麦"],
    "玉米螟": ["玉米", "辣椒"],
    "棉铃虫": ["番茄", "辣椒", "玉米"],
    "黄瓜蚜虫": ["黄瓜"],
    "柑橘红蜘蛛": ["柑橘"],
    "茶小绿叶蝉": ["茶树"],
    "茶尺蠖": ["茶树"],
    "油菜蚜虫": ["油菜"],
    "马铃薯蚜虫": ["马铃薯"],
    "大豆食心虫": ["大豆"],
    "草莓蓟马": ["草莓"],
    "斜纹夜蛾": ["番茄", "辣椒", "草莓"],
    "草地贪夜蛾": ["玉米"],
}

PEST_ENVIRONMENTS: dict[str, list[str]] = {
    "灰飞虱": ["温暖潮湿", "种植过密"],
    "烟粉虱": ["高温高湿", "通风不良"],
    "柑橘木虱": ["温暖潮湿", "光照不足"],
    "稻纵卷叶螟": ["高温高湿", "种植过密"],
    "二化螟": ["高温高湿", "田间积水"],
    "小麦蚜虫": ["低温阴雨", "氮肥过量"],
    "玉米螟": ["高温高湿", "种植过密"],
    "棉铃虫": ["高温高湿", "氮肥过量"],
    "黄瓜蚜虫": ["通风不良", "氮肥过量"],
    "柑橘红蜘蛛": ["高温高湿", "光照不足"],
    "茶小绿叶蝉": ["温暖潮湿", "种植过密"],
    "茶尺蠖": ["温暖潮湿", "通风不良"],
    "油菜蚜虫": ["低温阴雨", "氮肥过量"],
    "马铃薯蚜虫": ["低温阴雨", "氮肥过量"],
    "大豆食心虫": ["种植过密", "田间积水"],
    "草莓蓟马": ["高温高湿", "通风不良"],
    "斜纹夜蛾": ["高温高湿", "种植过密"],
    "草地贪夜蛾": ["高温高湿", "氮肥过量"],
}

RELATIONS = [
    Relation("易感病害", "作物容易感染的病害"),
    Relation("典型症状", "病害表现出的症状、病斑、霉层或萎蔫等异常表现"),
    Relation("高发条件", "病害容易发生的天气和环境条件"),
    Relation("推荐药剂", "防治病害推荐使用的农药或药剂"),
    Relation("药剂类别", "药剂所属的有效成分类别或种类"),
    Relation("传播媒介", "传播病害的昆虫、害虫或介体"),
    Relation("危害作物", "病害或害虫侵染、取食或危害的农作物"),
    Relation("适宜环境", "病害或害虫容易繁殖、发生的适宜环境条件"),
]


def build_graph() -> KnowledgeGraph:
    graph = KnowledgeGraph()
    for relation in RELATIONS:
        graph.add_relation(relation)

    def add(kind: str, name: str, description: str = "") -> str:
        eid = f"{kind}:{name}"
        graph.add_entity(Entity(eid, name, kind, description))
        return eid

    for crop in CROP_DISEASES:
        add("crop", crop)
    for symptoms in CROP_DISEASES.values():
        for disease in symptoms:
            add("disease", disease)
    for symptom in SYMPTOMS:
        add("symptom", symptom)
    for condition in CONDITIONS:
        add("condition", condition)
    for name, category in PESTICIDE_CLASSES:
        add("pesticide", name)
        if f"class:{category}" not in graph.entities:
            add("class", category)
    for pest in PEST_HOSTS:
        add("pest", pest)

    diseases = [d for group in CROP_DISEASES.values() for d in group]
    for crop, group in CROP_DISEASES.items():
        for disease in group:
            graph.add_edge(f"crop:{crop}", "易感病害", f"disease:{disease}")

    for i, disease in enumerate(diseases):
        d = f"disease:{disease}"
        for offset in (0, 7):
            graph.add_edge(d, "典型症状", f"symptom:{SYMPTOMS[(5 * i + offset) % len(SYMPTOMS)]}")
        for offset in (0, 3):
            graph.add_edge(d, "高发条件", f"condition:{CONDITIONS[(i + 5 * offset) % len(CONDITIONS)]}")
        if disease in VECTOR_DISEASES:
            a = 30 + (3 * i) % 10
            b = 30 + (3 * i + 3) % 10
        else:
            a = (7 * i + 1) % 30
            b = (7 * i + 12) % 30
        graph.add_edge(d, "推荐药剂", f"pesticide:{PESTICIDE_CLASSES[a][0]}")
        graph.add_edge(d, "推荐药剂", f"pesticide:{PESTICIDE_CLASSES[b][0]}")
        if disease in VECTOR_DISEASES:
            graph.add_edge(d, "传播媒介", f"pest:{VECTOR_DISEASES[disease]}")

    for pesticide, category in PESTICIDE_CLASSES:
        graph.add_edge(f"pesticide:{pesticide}", "药剂类别", f"class:{category}")

    for pest, crops in PEST_HOSTS.items():
        for crop in crops:
            graph.add_edge(f"pest:{pest}", "危害作物", f"crop:{crop}")
        for condition in PEST_ENVIRONMENTS[pest]:
            graph.add_edge(f"pest:{pest}", "适宜环境", f"condition:{condition}")

    # ------------------------------------------------------------------
    # Noisy but schema-compatible shortcuts. Real KGs contain many plausible
    # yet intent-mismatched routes; these edges make shortest-path search an
    # insufficient baseline and test whether semantic guidance is useful.
    # ------------------------------------------------------------------
    for i, (crop, group) in enumerate(CROP_DISEASES.items()):
        crop_id = f"crop:{crop}"
        # Direct crop-level observations/recommendations (shortcut relations).
        for offset in (0, 5):
            graph.add_edge(crop_id, "高发条件", f"condition:{CONDITIONS[(3 * i + offset) % len(CONDITIONS)]}")
            graph.add_edge(crop_id, "典型症状", f"symptom:{SYMPTOMS[(7 * i + offset) % len(SYMPTOMS)]}")
        for offset in (1, 11, 21):
            graph.add_edge(crop_id, "推荐药剂", f"pesticide:{PESTICIDE_CLASSES[(i * 3 + offset) % 30][0]}")
        for j, disease in enumerate(group):
            d = f"disease:{disease}"
            # A disease may also be described as harming its host crop; this
            # creates a shorter route than [传播媒介, 危害作物] for vector cases.
            graph.add_edge(d, "危害作物", crop_id)
            # General environmental suitability is related to, but not the same
            # intent as, an epidemic's high-incidence condition.
            for offset in (1, 6):
                graph.add_edge(d, "适宜环境", f"condition:{CONDITIONS[(i + j + offset) % len(CONDITIONS)]}")

    for i, pest in enumerate(PEST_HOSTS):
        # Direct pest-control recommendations provide plausible shortcut paths.
        for offset in (0, 3, 6):
            idx = 30 + (2 * i + offset) % 10
            graph.add_edge(f"pest:{pest}", "推荐药剂", f"pesticide:{PESTICIDE_CLASSES[idx][0]}")
    return graph


# Each schema defines the intended relation sequence and several natural-language
# paraphrases. The wording does not disclose edge identities or intermediate nodes.
SCHEMAS: list[dict] = [
    {
        "id": "S01", "start_type": "crop", "relations": ["易感病害", "推荐药剂"],
        "templates": [
            "{s}容易感染哪些病害，这些病害推荐使用什么药剂？",
            "针对{s}的易感病害，通常可以使用哪些防治药剂？",
            "{s}可能发生的病害需要用到哪些推荐药剂？",
        ],
    },
    {
        "id": "S02", "start_type": "crop", "relations": ["易感病害", "典型症状"],
        "templates": [
            "{s}容易感染的病害通常表现出哪些典型症状？",
            "{s}的易感病害会出现哪些症状表现？",
            "如果{s}感染了易感病害，常见症状是什么？",
        ],
    },
    {
        "id": "S03", "start_type": "crop", "relations": ["易感病害", "高发条件"],
        "templates": [
            "{s}容易感染的病害在哪些高发条件下容易发生？",
            "哪些环境条件会促使{s}的易感病害发生？",
            "{s}的易感病害通常与哪些高发条件有关？",
        ],
    },
    {
        "id": "S04", "start_type": "crop", "relations": ["易感病害", "推荐药剂", "药剂类别"],
        "templates": [
            "{s}容易感染的病害推荐使用哪些药剂，这些药剂属于什么类别？",
            "防治{s}易感病害的推荐药剂属于哪些药剂类别？",
            "针对{s}的易感病害，所用推荐药剂可以归入哪些类别？",
        ],
    },
    {
        "id": "S05", "start_type": "disease", "relations": ["推荐药剂", "药剂类别"],
        "templates": [
            "防治{s}的推荐药剂属于哪些药剂类别？",
            "{s}的推荐防治药剂可以归为哪些类别？",
            "针对{s}推荐使用的药剂，其所属药剂类别是什么？",
        ],
    },
    {
        "id": "S06", "start_type": "disease", "relations": ["传播媒介", "危害作物"],
        "templates": [
            "{s}通过什么传播媒介扩散，这些媒介又会危害哪些作物？",
            "哪种传播媒介可以传播{s}，它主要危害什么作物？",
            "{s}的传播媒介及其危害作物分别是什么？",
        ],
    },
    {
        "id": "S07", "start_type": "disease", "relations": ["传播媒介", "危害作物", "易感病害"],
        "templates": [
            "{s}的传播媒介所危害的作物，还容易感染哪些病害？",
            "由传播媒介扩散的{s}，其媒介危害的作物还可能感染哪些易感病害？",
            "{s}经传播媒介危害作物后，这些作物还有哪些易感病害？",
        ],
    },
    {
        "id": "S08", "start_type": "pest", "relations": ["危害作物", "易感病害", "推荐药剂"],
        "templates": [
            "{s}危害哪些作物，这些作物容易感染的病害推荐使用什么药剂？",
            "针对{s}所危害作物的易感病害，通常推荐哪些药剂？",
            "{s}危害的作物感染病害后，推荐使用哪些药剂？",
        ],
    },
    {
        "id": "S09", "start_type": "pest", "relations": ["危害作物", "易感病害", "典型症状"],
        "templates": [
            "{s}危害的作物容易感染哪些病害，这些病害有哪些典型症状？",
            "{s}所危害作物的易感病害通常表现出哪些症状？",
            "作物受到{s}危害后容易感染病害，其典型症状是什么？",
        ],
    },
    {
        "id": "S10", "start_type": "pest", "relations": ["危害作物", "易感病害", "高发条件"],
        "templates": [
            "{s}危害的作物容易感染的病害，在哪些高发条件下容易发生？",
            "{s}所危害作物的易感病害与哪些环境条件有关？",
            "受{s}危害的作物感染病害后，哪些高发条件会促使其发生？",
        ],
    },
    {
        "id": "S11", "start_type": "pest", "relations": ["危害作物", "易感病害", "推荐药剂", "药剂类别"],
        "templates": [
            "{s}危害的作物容易感染的病害，其推荐药剂都属于哪些药剂类别？",
            "沿害虫{s}的危害对象推理：受害作物易感病害的推荐药剂可归入哪些类别？",
            "{s}所危害作物的易感病害需用推荐药剂，这些药剂属于什么类别？",
        ],
    },
    {
        "id": "S12", "start_type": "disease", "relations": ["传播媒介", "危害作物", "易感病害", "推荐药剂"],
        "templates": [
            "{s}的传播媒介危害的作物容易感染的病害，推荐使用哪些药剂？",
            "由{s}的传播媒介继续推理：其危害作物的易感病害可用哪些推荐药剂？",
            "{s}经传播媒介危害的作物发生易感病害后，推荐用什么药剂？",
        ],
    },
    {
        "id": "S13", "start_type": "disease", "relations": ["传播媒介", "危害作物", "易感病害", "典型症状"],
        "templates": [
            "{s}的传播媒介危害的作物容易感染的病害，有哪些典型症状？",
            "沿{s}的传播媒介与危害作物继续推理：受害作物的易感病害有哪些症状？",
            "{s}经传播媒介危害的作物发生易感病害后，通常表现为何种症状？",
        ],
    },
]


def constrained_paths(graph: KnowledgeGraph, start_type: str, relations: list[str]) -> list[tuple[str, ...]]:
    found: list[tuple[str, ...]] = []

    def dfs(node: str, depth: int, path: tuple[str, ...], visited: set[str]) -> None:
        if depth == len(relations):
            found.append(path)
            return
        relation = relations[depth]
        for edge in graph.out_edges.get(node, []):
            if edge.relation != relation or edge.target in visited:
                continue
            dfs(edge.target, depth + 1, path + (edge.id,), visited | {edge.target})

    for entity in graph.entities.values():
        if entity.type == start_type:
            dfs(entity.id, 0, (), {entity.id})
    return found


def build_benchmark(graph: KnowledgeGraph, seed: int = SEED) -> dict:
    rng = random.Random(seed)
    records: list[dict] = []
    per_schema = {}
    for schema in SCHEMAS:
        paths = constrained_paths(graph, schema["start_type"], schema["relations"])
        rng.shuffle(paths)
        # Stratified allocation: 4 retrieval-memory examples, 2 calibration
        # examples, then up to 12 untouched test examples per intent schema.
        allocations = [("train", min(4, len(paths)))]
        used = allocations[0][1]
        allocations.append(("calibration", min(2, max(0, len(paths) - used))))
        used += allocations[-1][1]
        allocations.append(("test", min(12, max(0, len(paths) - used))))
        cursor = 0
        per_schema[schema["id"]] = {"available": len(paths)}
        for split, count in allocations:
            per_schema[schema["id"]][split] = count
            for local_i in range(count):
                path = paths[cursor]
                cursor += 1
                source = graph.edge(path[0]).source
                nodes = graph.traverse(source, path)
                target = nodes[-1]
                template = schema["templates"][local_i % len(schema["templates"])]
                question = template.format(s=graph.entities[source].name)
                prefix = {"train": "TR", "calibration": "CA", "test": "TE"}[split]
                records.append(
                    {
                        "id": f"{schema['id']}-{prefix}{local_i + 1:02d}",
                        "split": split,
                        "schema_id": schema["id"],
                        "question": question,
                        "source": source,
                        "target": target,
                        "path": list(path),
                        "relation_sequence": list(schema["relations"]),
                        "hop_count": len(path),
                        "template_index": local_i % len(schema["templates"]),
                    }
                )
    return {
        "name": "AgriPath-KG-Bench v1",
        "version": "1.0",
        "seed": seed,
        "description": "Controlled, fully synthetic Chinese multi-relation KG path-search benchmark.",
        "schemas": SCHEMAS,
        "records": records,
        "counts": {
            split: sum(r["split"] == split for r in records) for split in ["train", "calibration", "test"]
        },
        "per_schema": per_schema,
    }


def save_graph_and_benchmark(directory: str | Path) -> tuple[KnowledgeGraph, dict]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    graph = build_graph()
    benchmark = build_benchmark(graph)
    graph.save(directory / "agripath_kg.json")
    (directory / "benchmark.json").write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return graph, benchmark


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "data"
    g, b = save_graph_and_benchmark(root)
    print(json.dumps(g.stats(), ensure_ascii=False, indent=2))
    print(json.dumps(b["counts"], ensure_ascii=False))
    print(json.dumps(b["per_schema"], ensure_ascii=False, indent=2))
