import networkx as nx
import pytest

from ctopo.core.partition import validate_atom_indices, skeleton_from_donors


def test_validate_atom_indices_dedup_and_sort():
    assert validate_atom_indices(10, [3, 1, 3, 2], 'x') == [1, 2, 3]


def test_validate_atom_indices_rejects_bool():
    with pytest.raises(TypeError):
        validate_atom_indices(10, [True], 'x')  # bool is rejected


def test_validate_atom_indices_out_of_range():
    with pytest.raises(ValueError):
        validate_atom_indices(3, [3], 'x')


def test_skeleton_from_donors():
    # meta-substituted benzene: 0-1-2-3(-7)-4-5-6-1
    G = nx.Graph()
    G.add_edges_from([(0, 1), (1, 2), (1, 6), (2, 3), (3, 4), (3, 7), (4, 5), (5, 6)])

    skel = skeleton_from_donors(G, [0, 7])
    assert skel == {0, 1, 2, 3, 7}


def test_skeleton_from_donors_union_of_multiple_shortest_paths():
    # para-substituted benzene: 0-1-2-3(-7)-4-5-6-1
    G = nx.Graph()
    G.add_edges_from([(0, 1), (1, 2), (1, 6), (2, 3), (3, 4), (4, 5), (4, 7), (5, 6)])

    skel = skeleton_from_donors(G, [0, 7])
    assert skel == {0, 1, 2, 3, 4, 5, 6, 7}


