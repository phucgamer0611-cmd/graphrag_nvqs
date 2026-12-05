import networkx as nx

from backend.indexing.communities import (
    detect_communities,
    paper_level,
    project_communities_at_level,
    validate_community_hierarchy,
)


def _halve(graph, nodes):
    ordered = sorted(nodes)
    if len(ordered) < 2:
        return [ordered]
    middle = len(ordered) // 2
    return [ordered[:middle], ordered[middle:]]


def test_paper_level_maps_library_fine_to_paper_coarse():
    assert [paper_level(level, 4) for level in range(4)] == [3, 2, 1, 0]


def test_hierarchy_covers_every_entity_and_c0_is_coarsest():
    graph = nx.path_graph([f"entity-{index}" for index in range(16)])
    communities = detect_communities(
        graph,
        max_community_size=2,
        max_levels=4,
        partitioner=_halve,
    )
    validate_community_hierarchy(communities, set(graph.nodes), 4)
    counts = {
        level: len(project_communities_at_level(communities, level))
        for level in range(4)
    }
    assert counts == {0: 1, 1: 2, 2: 4, 3: 8}
    assert all(
        community.paper_level == paper_level(community.level, 4)
        for community in communities
    )
    assert sum(community.parent_id is not None for community in communities) == len(
        communities
    ) - counts[0]


def test_isolated_entities_share_one_flagged_community_at_each_level():
    graph = nx.path_graph([f"node-{index}" for index in range(8)])
    graph.add_nodes_from(["alone-1", "alone-2"])
    communities = detect_communities(
        graph,
        max_community_size=2,
        max_levels=3,
        partitioner=_halve,
    )
    isolated = [community for community in communities if community.is_isolated]
    assert len(isolated) == 3
    assert all(set(community.entity_ids) == {"alone-1", "alone-2"} for community in isolated)
    assert [community.paper_level for community in isolated] == [0, 1, 2]
    validate_community_hierarchy(communities, set(graph.nodes), 3)


def test_unsplittable_graph_has_one_level_without_child_edges():
    graph = nx.empty_graph(["solo"])
    communities = detect_communities(graph, max_levels=4)
    assert len(communities) == 1
    assert communities[0].paper_level == 0
    assert communities[0].parent_id is None
    validate_community_hierarchy(communities, {"solo"}, 1)
