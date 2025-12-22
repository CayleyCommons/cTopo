from __future__ import annotations

import pytest
import networkx as nx
from rdkit import RDLogger

from ctopo.io import ligand_from_smiles
from ctopo.core.ligand import SmilesSettings
from ctopo.trees.build import LevelSpec, build_ligand_tree, validate_levels

# turn off RDKit warning messages
RDLogger.DisableLog('rdApp.*')


def _find_root(T: nx.DiGraph) -> int:
    roots = [n for n in T.nodes if T.in_degree(n) == 0]
    assert len(roots) == 1
    return int(roots[0])


def _leaf_nodes(T: nx.DiGraph) -> list[int]:
    return [int(n) for n in T.nodes if T.nodes[n].get('kind') == 'ligand']


def test_validate_levels_accepts_reasonable_default_sequence() -> None:
    levels = (
        'denticity',
        ('topo',),
        ('skeleton',),
        ('skeleton', 'bonds'),
        ('skeleton', 'da', 'bonds'),
        'ligand',
    )
    specs = validate_levels(levels, require_leaf=True)
    assert isinstance(specs, list)
    assert specs[0].kind_norm == 'denticity'
    assert specs[-1].kind_norm == 'ligand'


def test_validate_levels_requires_ligand_leaf() -> None:
    levels = (
        'denticity',
        ('topo',),
        ('skeleton',),
    )
    with pytest.raises(ValueError):
        validate_levels(levels, require_leaf=True)


def test_validate_levels_rejects_wrong_kind_order() -> None:
    # skeleton before topo is invalid (must be denticity -> topo -> skeleton -> ligand)
    levels = (
        'denticity',
        ('skeleton',),
        ('topo',),
        'ligand',
    )
    with pytest.raises(ValueError):
        validate_levels(levels, require_leaf=True)


def test_validate_levels_rejects_losing_flags_between_levels() -> None:
    # DA gets lost between adjacent skeleton levels -> invalid
    levels = (
        'denticity',
        ('skeleton', 'da'),
        ('skeleton', 'bonds'),
        'ligand',
    )
    with pytest.raises(ValueError):
        validate_levels(levels, require_leaf=True)


def test_validate_levels_rejects_losing_da_from_topo_to_skeleton() -> None:
    # DA requested at topo level but lost at skeleton -> invalid
    levels = (
        'denticity',
        ('topo', 'da'),
        ('skeleton',),
        'ligand',
    )
    with pytest.raises(ValueError):
        validate_levels(levels, require_leaf=True)


def test_build_ligand_tree_leaf_count_and_leaf_nodes_no_collapse() -> None:
    # Two identical ligands + one different
    ss = SmilesSettings(canonical=True, isomeric=True)

    lig1 = ligand_from_smiles('CC[O:1]CC[NH:2]C', smiles_settings=ss)
    lig2 = ligand_from_smiles('CC[O:1]CC[NH:2]C', smiles_settings=ss)
    lig3 = ligand_from_smiles('NCC[O:1]CC[NH:2]C', smiles_settings=ss)

    T = build_ligand_tree(
        [lig1, lig2, lig3],
        levels=(
            'denticity',
            ('topo',),
            ('skeleton',),
            ('skeleton', 'bonds'),
            ('skeleton', 'da', 'bonds'),
            'ligand',
        ),
        collapse_leaves=False,
        include_leaf_svg=False,
    )

    root = _find_root(T)
    assert int(T.nodes[root].get('kind')) if isinstance(T.nodes[root].get('kind'), int) else True  # just no crash
    assert int(T.nodes[root].get('leaf_count', 0)) == 3

    leaves = _leaf_nodes(T)
    assert len(leaves) == 3

    # each leaf should represent exactly one source ligand in non-collapsed mode
    for n in leaves:
        assert int(T.nodes[n].get('count', 0)) == 1
        assert 'source_index' in T.nodes[n]


def test_build_ligand_tree_leaf_count_and_leaf_nodes_with_collapse() -> None:
    ss = SmilesSettings(canonical=True, isomeric=True)

    lig1 = ligand_from_smiles('CC[O:1]CC[NH:2]C', smiles_settings=ss)
    lig2 = ligand_from_smiles('CC[O:1]CC[NH:2]C', smiles_settings=ss)
    lig3 = ligand_from_smiles('NCC[O:1]CC[NH:2]C', smiles_settings=ss)

    T = build_ligand_tree(
        [lig1, lig2, lig3],
        levels=(
            'denticity',
            ('topo',),
            ('skeleton',),
            ('skeleton', 'bonds'),
            ('skeleton', 'da', 'bonds'),
            'ligand',
        ),
        collapse_leaves=True,
        include_leaf_svg=False,
    )

    root = _find_root(T)
    assert int(T.nodes[root].get('leaf_count', 0)) == 3

    leaves = _leaf_nodes(T)
    assert len(leaves) == 2  # collapsed: two unique ligands

    counts = sorted(int(T.nodes[n].get('count', 0)) for n in leaves)
    assert counts == [1, 2]  # one appears twice, one once

    for n in leaves:
        assert 'source_index' not in T.nodes[n]  # collapsed leaves are not per-source
        assert 'smiles' in T.nodes[n]


