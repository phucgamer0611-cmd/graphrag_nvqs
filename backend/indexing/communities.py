"""Build a Leiden hierarchy whose paper level zero is the coarsest level."""

import hashlib
from dataclasses import dataclass
from typing import Any, Callable

import networkx as nx

from backend.graph.neo4j_client import Neo4jClient


@dataclass(frozen=True)
class Community:
    community_id: str
    level: int
    paper_level: int
    entity_ids: tuple[str, ...]
    parent_id: str | None
    algorithm: str
    is_isolated: bool = False


def paper_level(lib_level: int, n_levels: int) -> int:
    if n_levels < 1 or not 0 <= lib_level < n_levels:
        raise ValueError("lib_level must be in the range [0, n_levels).")
    return n_levels - 1 - lib_level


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
    ig_graph = ig.Graph(
        n=len(node_list),
        edges=[(left, right) for left, right, _ in edges],
        directed=False,
    )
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


def _stable_id(
    lib_level: int,
    entity_ids: list[str],
    parent_id: str | None,
    isolated: bool,
) -> str:
    payload = "\0".join(
        [str(lib_level), parent_id or "", "isolated" if isolated else "graph", *sorted(entity_ids)]
    ).encode("utf-8")
    return f"community-{hashlib.sha256(payload).hexdigest()[:16]}"


def detect_communities(
    graph: nx.Graph,
    max_community_size: int = 10,
    max_levels: int = 4,
    partitioner: Callable[[nx.Graph, list[str]], list[list[str]]] | None = None,
) -> list[Community]:
    if max_community_size < 2:
        raise ValueError("max_community_size must be at least 2.")
    if max_levels < 1:
        raise ValueError("max_levels must be at least 1.")
    nodes = sorted(str(node) for node in graph.nodes)
    if not nodes:
        return []
    partitioner = partitioner or _leiden_partition
    algorithm_name = "Leiden" if partitioner is _leiden_partition else "custom"
    isolates = sorted(node for node in nodes if graph.degree(node) == 0)
    connected_nodes = sorted(set(nodes) - set(isolates))
    roots = [
        sorted(component)
        for component in nx.connected_components(graph.subgraph(connected_nodes))
    ] if connected_nodes else []
    roots.sort(key=lambda members: tuple(members))
    drafts: list[dict[str, Any]] = []
    max_depth = 0

    def recurse(
        members: list[str],
        paper_depth: int,
        parent_draft: int | None,
        isolated_group: bool = False,
    ) -> None:
        nonlocal max_depth
        member_ids = sorted(set(members))
        draft_index = len(drafts)
        drafts.append(
            {
                "members": member_ids,
                "paper_depth": paper_depth,
                "parent_draft": parent_draft,
                "isolated": isolated_group,
                "algorithm": algorithm_name,
            }
        )
        max_depth = max(max_depth, paper_depth)
        if paper_depth + 1 >= max_levels or len(member_ids) < 2:
            return
        if len(member_ids) <= max_community_size:
            return
        try:
            groups = [
                sorted(set(group))
                for group in partitioner(graph, member_ids)
                if group
            ]
        except (RuntimeError, ValueError):
            return
        flattened = [item for group in groups for item in group]
        valid = (
            len(groups) > 1
            and all(set(group).issubset(member_ids) for group in groups)
            and set(flattened) == set(member_ids)
            and len(flattened) == len(set(flattened))
            and all(len(group) < len(member_ids) for group in groups)
        )
        if not valid:
            return
        groups.sort(key=lambda group: tuple(group))
        for group in groups:
            recurse(group, paper_depth + 1, draft_index)

    for root in roots:
        recurse(root, 0, None)
    if isolates:
        recurse(isolates, 0, None, isolated_group=True)

    n_levels = max_depth + 1
    leaves = [
        index
        for index, draft in enumerate(drafts)
        if not any(item["parent_draft"] == index for item in drafts)
    ]
    for leaf_index in leaves:
        parent_index = leaf_index
        current_depth = drafts[leaf_index]["paper_depth"]
        while current_depth < n_levels - 1:
            current_depth += 1
            parent = drafts[parent_index]
            drafts.append(
                {
                    "members": parent["members"],
                    "paper_depth": current_depth,
                    "parent_draft": parent_index,
                    "isolated": parent["isolated"],
                    "algorithm": f"{parent['algorithm']}+terminal",
                }
            )
            parent_index = len(drafts) - 1

    communities: list[Community] = []
    draft_to_id: dict[int, str] = {}
    for index, draft in enumerate(drafts):
        lib_level = n_levels - 1 - draft["paper_depth"]
        parent_id = (
            draft_to_id[draft["parent_draft"]]
            if draft["parent_draft"] is not None
            else None
        )
        community_id = _stable_id(
            lib_level,
            draft["members"],
            parent_id,
            draft["isolated"],
        )
        draft_to_id[index] = community_id
        communities.append(
            Community(
                community_id=community_id,
                level=lib_level,
                paper_level=paper_level(lib_level, n_levels),
                entity_ids=tuple(draft["members"]),
                parent_id=parent_id,
                algorithm=draft["algorithm"],
                is_isolated=draft["isolated"],
            )
        )
    return communities


def project_communities_at_level(
    communities: list[Community],
    level: int,
) -> list[Community]:
    if level < 0:
        raise ValueError("paper level cannot be negative.")
    return [community for community in communities if community.paper_level == level]


def communities_at_level(client: Neo4jClient, level: int) -> list[dict[str, Any]]:
    if level < 0:
        raise ValueError("paper level cannot be negative.")
    return client.read_only_query(
        "MATCH (community:Community) WHERE community.paper_level = $level "
        "RETURN community.community_id AS community_id, "
        "community.level AS level, community.paper_level AS paper_level, "
        "community.title AS title, community.summary AS summary, "
        "community.findings_json AS findings_json, community.rating AS rating, "
        "community.low_quality AS low_quality, community.n_entities AS n_entities, "
        "community.isolated AS isolated ORDER BY community.community_id",
        {"level": level},
    )


def store_communities(
    client: Neo4jClient,
    communities: list[Community],
    batch_size: int = 500,
) -> None:
    client.write_query("MATCH (community:Community) DETACH DELETE community")
    client.write_query("MATCH ()-[membership:IN_COMMUNITY]->() DELETE membership")
    community_rows = [
        {
            "community_id": item.community_id,
            "level": item.level,
            "paper_level": item.paper_level,
            "title": "",
            "summary": "",
            "rating": 0.0,
            "low_quality": False,
            "findings_json": "[]",
            "report_llm_calls": 0,
            "n_entities": len(item.entity_ids),
            "algorithm": item.algorithm,
            "isolated": item.is_isolated,
        }
        for item in communities
    ]
    membership_rows = [
        {"entity_id": entity_id, "community_id": item.community_id}
        for item in communities
        for entity_id in item.entity_ids
    ]
    parent_rows = [
        {"child_id": item.community_id, "parent_id": item.parent_id}
        for item in communities
        if item.parent_id
    ]
    client.write_batch(
        "UNWIND $rows AS row MERGE (community:Community {community_id: row.community_id}) "
        "SET community.level = row.level, community.paper_level = row.paper_level, "
        "community.title = row.title, community.summary = row.summary, "
        "community.rating = row.rating, community.low_quality = row.low_quality, "
        "community.findings_json = row.findings_json, "
        "community.report_llm_calls = row.report_llm_calls, "
        "community.n_entities = row.n_entities, community.algorithm = row.algorithm, "
        "community.isolated = row.isolated",
        community_rows,
        batch_size,
    )
    client.write_batch(
        "UNWIND $rows AS row MATCH (entity:Entity {entity_id: row.entity_id}) "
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


def validate_community_hierarchy(
    communities: list[Community],
    entity_ids: set[str],
    n_levels: int,
) -> None:
    by_id = {community.community_id: community for community in communities}
    for community in communities:
        if community.parent_id is None:
            if community.paper_level != 0:
                raise ValueError("Only coarsest-level communities may be roots.")
        elif community.parent_id not in by_id:
            raise ValueError(f"Missing parent for community {community.community_id}.")
        else:
            parent = by_id[community.parent_id]
            if parent.paper_level != community.paper_level - 1:
                raise ValueError("A child community must point to exactly one coarser parent.")
    for level in range(n_levels):
        level_entities = {
            entity_id
            for community in communities
            if community.paper_level == level
            for entity_id in community.entity_ids
        }
        if level_entities != entity_ids:
            raise ValueError(f"Community level C{level} does not cover every entity.")


def build_communities(
    client: Neo4jClient,
    max_community_size: int = 10,
    max_levels: int = 4,
) -> dict[str, Any]:
    entity_rows = client.read_only_query(
        "MATCH (entity:Entity) RETURN entity.entity_id AS entity_id ORDER BY entity.entity_id"
    )
    graph = nx.Graph()
    graph.add_nodes_from(row["entity_id"] for row in entity_rows)
    relationship_rows = client.read_only_query(
        "MATCH (source:Entity)-[relationship:RELATED]->(target:Entity) "
        "RETURN source.entity_id AS source, target.entity_id AS target, "
        "relationship.weight AS weight"
    )
    for row in relationship_rows:
        graph.add_edge(row["source"], row["target"], weight=float(row.get("weight") or 1.0))
    communities = detect_communities(
        graph,
        max_community_size=max_community_size,
        max_levels=max_levels,
    )
    n_levels = max((item.paper_level for item in communities), default=-1) + 1
    validate_community_hierarchy(communities, set(graph.nodes), n_levels)
    store_communities(client, communities)
    algorithms = sorted({item.algorithm for item in communities})
    non_isolated = graph.subgraph(node for node in graph if graph.degree(node) > 0)
    components = list(nx.connected_components(non_isolated))
    return {
        "community_count": len(communities),
        "entity_count": graph.number_of_nodes(),
        "relationship_count": graph.number_of_edges(),
        "communities_by_level": {
            str(level): sum(item.paper_level == level for item in communities)
            for level in range(n_levels)
        },
        "paper_levels": list(range(n_levels)),
        "isolated_entity_count": sum(graph.degree(node) == 0 for node in graph),
        "connected_component_count": len(components),
        "largest_component_size": max((len(component) for component in components), default=0),
        "child_of_count": sum(item.parent_id is not None for item in communities),
        "algorithm": ", ".join(algorithms) if algorithms else "none",
    }
