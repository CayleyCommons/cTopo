from __future__ import annotations

import random

import networkx as nx

from ctopo.descriptors.atom_hashes import atomic_invariants_from_graph
from ctopo.descriptors.atom_pairs import atom_pairs_sparse_counts

from _toy_helpers import _toy_graph


def _total_count(fp: dict[int, int]) -> int:
    return int(sum(fp.values()))


def _count_pairs_by_cutoff(
    G: nx.Graph,
    *,
    min_d: int,
    max_d: int,
    emit_from: set[int] | None = None,
) -> int:
    nodes = sorted(G.nodes())
    n = 0
    for i in nodes:
        dist_map = nx.single_source_shortest_path_length(G, i, cutoff=max_d)
        for j, d in dist_map.items():
            if j <= i:
                continue
            if d < min_d or d > max_d:
                continue
            if emit_from is not None and (i not in emit_from) and (j not in emit_from):
                continue
            n += 1
    return n


def test_atom_pairs_deterministic_under_edge_insertion_order() -> None:
    G = _toy_graph()

    # Rebuild the same graph with reversed node and edge insertion order.
    H = nx.Graph()
    for n in sorted(G.nodes(), reverse=True):
        H.add_node(n, **G.nodes[n])
    for u, v, d in reversed(list(G.edges(data=True))):
        H.add_edge(u, v, **d)

    props = ['Z', 'degree', 'num_hs', 'charge', 'aromatic', 'in_ring']
    inv_G = atomic_invariants_from_graph(G, props)
    inv_H = atomic_invariants_from_graph(H, props)

    fp_G = atom_pairs_sparse_counts(G, inv_G, min_distance=1, max_distance=10)
    fp_H = atom_pairs_sparse_counts(H, inv_H, min_distance=1, max_distance=10)

    assert fp_G == fp_H


def test_atom_pairs_invariant_to_node_permutation_isomorphism() -> None:
    G = _toy_graph()
    props = ['Z', 'degree', 'num_hs', 'charge', 'aromatic', 'in_ring']
    inv = atomic_invariants_from_graph(G, props)

    fp = atom_pairs_sparse_counts(G, inv, min_distance=1, max_distance=10)

    # Permute node labels 0..n-1 -> 0..n-1 (graph remains isomorphic).
    nodes = sorted(G.nodes())
    perm = nodes[:]
    random.Random(123).shuffle(perm)
    mapping = {old: new for old, new in zip(nodes, perm)}

    H = nx.relabel_nodes(G, mapping, copy=True)
    props = ['Z', 'degree', 'num_hs', 'charge', 'aromatic', 'in_ring']
    inv_H = atomic_invariants_from_graph(H, props)
    fp_H = atom_pairs_sparse_counts(H, inv_H, min_distance=1, max_distance=10)

    assert fp == fp_H


def test_atom_pairs_respects_distance_cutoffs() -> None:
    G = _toy_graph()
    props = ['Z', 'degree', 'num_hs', 'charge', 'aromatic', 'in_ring']
    inv = atomic_invariants_from_graph(G, props)

    # Distance 1 only -> exactly number of edges (5) pairs included.
    fp_d1 = atom_pairs_sparse_counts(G, inv, min_distance=1, max_distance=1)
    assert _total_count(fp_d1) == _count_pairs_by_cutoff(G, min_d=1, max_d=1)

    # Distance 2 only
    fp_d2 = atom_pairs_sparse_counts(G, inv, min_distance=2, max_distance=2)
    assert _total_count(fp_d2) == _count_pairs_by_cutoff(G, min_d=2, max_d=2)


def test_atom_pairs_emit_from_endpoint_or_semantics() -> None:
    G = _toy_graph()
    props = ['Z', 'degree', 'num_hs', 'charge', 'aromatic', 'in_ring']
    inv = atomic_invariants_from_graph(G, props)

    # Empty emit_from -> include nothing
    fp_empty = atom_pairs_sparse_counts(G, inv, emit_from=[], min_distance=1, max_distance=30)
    assert fp_empty == {}

    # Single anchor atom -> all pairs involving that atom
    emit = {0}
    fp = atom_pairs_sparse_counts(G, inv, emit_from=emit, min_distance=1, max_distance=30)
    assert _total_count(fp) == _count_pairs_by_cutoff(G, min_d=1, max_d=30, emit_from=emit)

    # Two atoms -> all pairs with at least one endpoint in the set
    emit2 = {0, 1}
    fp2 = atom_pairs_sparse_counts(G, inv, emit_from=emit2, min_distance=1, max_distance=30)
    assert _total_count(fp2) == _count_pairs_by_cutoff(G, min_d=1, max_d=30, emit_from=emit2)


def test_atom_pairs_pair_info_matches_counts() -> None:
    G = _toy_graph()
    props = ['Z', 'degree', 'num_hs', 'charge', 'aromatic', 'in_ring']
    inv = atomic_invariants_from_graph(G, props)

    pair_info: dict[int, list[dict[str, int]]] = {}
    fp = atom_pairs_sparse_counts(G, inv, min_distance=1, max_distance=10, pair_info=pair_info)

    # For each feature id, the number of recorded contributing pairs must match the count.
    for fid, c in fp.items():
        assert fid in pair_info
        assert len(pair_info[fid]) == c


