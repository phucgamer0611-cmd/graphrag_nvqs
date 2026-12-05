"""Phát hiện cộng đồng phân cấp và chiếu đúng cấp truy vấn."""

import hashlib
from dataclasses import dataclass
from typing import Any, Callable

import networkx as nx

from backend.graph.neo4j_client import Neo4jClient


@dataclass(frozen=True)
class Community:
    community_id: str
    level: int
    entity_keys: tuple[str, ...]
    parent_id: str | None
    algorithm: str


def _leiden_partition(graph: nx.Graph, nodes: list[str]) -> list[list[str]]:
    import igraph as ig
    import leidenalg

    subgraph = graph.subgraph(nodes)
    node_list = sorted(subgraph.nodes)
    index = {node: position for position, node in enumerate(node_list)}
    edges = [
        (index[source], index[target], float(data.get("weight", 1.0)))
        for source, target, data in subgraph.edges(data=True)
    ]
    ig_graph = ig.Graph(n=len(node_list), edges=[(left, right) for left, right, _ in edges], directed=False)
    ig_graph.vs["name"] = node_list
    if edges:
        ig_graph.es["weight"] = [weight for _, _, weight in edges]
    partition = leidenalg.find_partition(
        ig_graph,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight" if edges else None,
        resolution_parameter=1.0,
        seed=42,
    )
    return [[node_list[index] for index in group] for group in partition]


def _louvain_partition(graph: nx.Graph, nodes: list[str]) -> list[list[str]]:
    subgraph = graph.subgraph(nodes)
    groups = nx.community.louvain_communities(subgraph, weight="weight", seed=42)
    return [sorted(group) for group in groups]


def _balanced_split(nodes: list[str]) -> list[list[str]]:
    midpoint = len(nodes) // 2
    return [nodes[:midpoint], nodes[midpoint:]]


def _stable_id(level: int, nodes: list[str]) -> str:
    payload = "\0".join(sorted(nodes)).encode("utf-8")
    return f"c{level}-{hashlib.sha256(payload).hexdigest()[:12]}"


def detect_communities(
    graph: nx.Graph,
    max_community_size: int = 10,
    max_levels: int = 4,
    partitioner: Callable[[nx.Graph, list[str]], list[list[str]]] | None = None,
) -> list[Community]:
    if max_community_size < 2:
        raise ValueError("max_community_size phải ít nhất là 2.")
    if max_levels < 1:
        raise ValueError("max_levels phải ít nhất là 1.")
    nodes = sorted(str(node) for node in graph.nodes)
    if not nodes:
        return []

    algorithm_name = "custom"
    if partitioner is None:
        try:
            import igraph  # noqa: F401
            import leidenalg  # noqa: F401

            partitioner = _leiden_partition
            algorithm_name = "Leiden"
        except ImportError:
            partitioner = _louvain_partition
            algorithm_name = "Louvain"

    communities: list[Community] = []
    visited: set[tuple[str, ...]] = set()

    def recurse(
        members: list[str],
        level: int,
        parent_id: str | None,
        used_algorithm: str,
    ) -> None:
        members = sorted(set(members))
        if not members:
            return
        signature = tuple(members)
        if signature in visited:
            return
        visited.add(signature)
        community_id = _stable_id(level, members)
        communities.append(
            Community(community_id, level, tuple(members), parent_id, used_algorithm)
        )
        if len(members) <= max_community_size or level + 1 >= max_levels:
            return

        try:
            groups = [sorted(set(group)) for group in partitioner(graph, members) if group]
        except (RuntimeError, ValueError):
            groups = []
        groups = [group for group in groups if set(group).issubset(set(members))]
        if len(groups) < 2 or any(len(group) >= len(members) for group in groups):
            groups = _balanced_split(members)
            child_algorithm = f"{used_algorithm}+balanced-fallback"
        else:
            child_algorithm = used_algorithm
        flattened = [node for group in groups for node in group]
        if set(flattened) != set(members) or len(flattened) != len(set(flattened)):
            groups = _balanced_split(members)
            child_algorithm = f"{used_algorithm}+balanced-fallback"
        for group in groups:
            recurse(group, level + 1, community_id, child_algorithm)

    try:
        top_groups = [sorted(set(group)) for group in partitioner(graph, nodes) if group]
    except (RuntimeError, ValueError):
        top_groups = []
    top_groups = [group for group in top_groups if set(group).issubset(set(nodes))]
    flattened = [node for group in top_groups for node in group]
    if not top_groups or set(flattened) != set(nodes) or len(flattened) != len(set(flattened)):
        top_groups = [sorted(component) for component in nx.connected_components(graph)]
        if not top_groups:
            top_groups = [[node] for node in nodes]
    for group in sorted(top_groups, key=lambda group: tuple(group)):
        recurse(group, 0, None, algorithm_name)
    return communities


def project_communities_at_level(
    communities: list[Community],
    level: int,
) -> list[Community]:
    if level < 0:
        raise ValueError("Cấp cộng đồng không được âm.")
    parents_with_children = {community.parent_id for community in communities if community.parent_id}
    return [
        community
        for community in communities
        if community.level == level
        or (community.level < level and community.community_id not in parents_with_children)
    ]


def communities_at_level(client: Neo4jClient, level: int) -> list[dict[str, Any]]:
    if level < 0:
        raise ValueError("Cấp cộng đồng không được âm.")
    level_rows = client.read_only_query(
        "MATCH (community:Community) RETURN count(DISTINCT community.level) AS level_count"
    )
    level_count = int(level_rows[0]["level_count"]) if level_rows else 0
    if level_count < 2:
        return client.read_only_query(
            "MATCH (community:Community) WHERE community.level <= $level "
            "RETURN community.community_id AS community_id, community.level AS level, "
            "community.title AS title, community.summary AS summary, "
            "community.findings_json AS findings_json, community.rating AS rating, "
            "community.low_quality AS low_quality, community.size AS size "
            "ORDER BY community.community_id",
            {"level": level},
        )
    return client.read_only_query(
        "MATCH (community:Community) "
        "WHERE community.level = $level OR "
        "(community.level < $level AND NOT ()-[:CHILD_OF]->(community)) "
        "RETURN community.community_id AS community_id, community.level AS level, "
        "community.title AS title, community.summary AS summary, "
        "community.findings_json AS findings_json, community.rating AS rating, "
        "community.low_quality AS low_quality, "
        "community.size AS size ORDER BY community.community_id",
        {"level": level},
    )


def store_communities(client: Neo4jClient, communities: list[Community], batch_size: int = 500) -> None:
    client.write_query("MATCH (community:Community) DETACH DELETE community")
    community_rows = [
        {
            "community_id": item.community_id,
            "level": item.level,
            "title": "",
            "summary": "",
            "findings_json": "[]",
            "rating": 0.0,
            "low_quality": False,
            "report_llm_calls": 0,
            "size": len(item.entity_keys),
            "algorithm": item.algorithm,
        }
        for item in communities
    ]
    membership_rows = [
        {"entity_key": entity_key, "community_id": item.community_id}
        for item in communities
        for entity_key in item.entity_keys
    ]
    parent_rows = [
        {"child_id": item.community_id, "parent_id": item.parent_id}
        for item in communities
        if item.parent_id
    ]
    client.write_batch(
        "UNWIND $rows AS row MERGE (community:Community {community_id: row.community_id}) "
        "SET community.level = row.level, community.title = row.title, community.summary = row.summary, "
        "community.findings_json = row.findings_json, community.rating = row.rating, "
        "community.low_quality = row.low_quality, "
        "community.report_llm_calls = row.report_llm_calls, "
        "community.size = row.size, community.algorithm = row.algorithm",
        community_rows,
        batch_size,
    )
    client.write_batch(
        "UNWIND $rows AS row MATCH (entity:Entity {key: row.entity_key}) "
        "MATCH (community:Community {community_id: row.community_id}) "
        "MERGE (entity)-[:IN_COMMUNITY]->(community)",
        membership_rows,
        batch_size,
    )
    client.write_batch(
        "UNWIND $rows AS row MATCH (child:Community {community_id: row.child_id}) "
        "MATCH (parent:Community {community_id: row.parent_id}) "
        "MERGE (child)-[:CHILD_OF]->(parent)",
        parent_rows,
        batch_size,
    )


def build_communities(
    client: Neo4jClient,
    max_community_size: int = 10,
    max_levels: int = 4,
) -> dict[str, Any]:
    entity_rows = client.read_only_query("MATCH (entity:Entity) RETURN entity.key AS key ORDER BY entity.key")
    graph = nx.Graph()
    graph.add_nodes_from(row["key"] for row in entity_rows)
    relationship_rows = client.read_only_query(
        "MATCH (source:Entity)-[relationship:RELATED]->(target:Entity) "
        "RETURN source.key AS source, target.key AS target, relationship.weight AS weight"
    )
    for row in relationship_rows:
        graph.add_edge(row["source"], row["target"], weight=float(row.get("weight") or 1.0))
    communities = detect_communities(
        graph,
        max_community_size=max_community_size,
        max_levels=max_levels,
    )
    store_communities(client, communities)
    algorithms = sorted({community.algorithm for community in communities})
    return {
        "community_count": len(communities),
        "entity_count": graph.number_of_nodes(),
        "relationship_count": graph.number_of_edges(),
        "algorithm": ", ".join(algorithms) if algorithms else "none",
        "communities_by_level": {
            str(level): sum(community.level == level for community in communities)
            for level in sorted({community.level for community in communities})
        },
    }
