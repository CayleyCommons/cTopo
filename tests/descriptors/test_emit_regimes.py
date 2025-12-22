from __future__ import annotations

from ctopo.descriptors.fingerprint import fingerprint_from_structure
from ctopo.descriptors.morgan import MorganSpec

from _toy_helpers import _S, _toy_graph


def test_emit_from_substituent_matches_explicit() -> None:
    spec = MorganSpec(radius=1, use_bond_types=True, use_chirality=False)
    props = ['atom_type', 'Z', 'degree', 'num_hs', 'charge', 'in_ring']

    s = _S(_toy_graph())
    fp_reg = fingerprint_from_structure(
        structure=s,
        kind='morgan',
        spec=spec,
        atomic_properties=props,
        emit_from='substituent',
        output='sparse_counts',
    )

    # explicit list uses ORIGINAL atom indices (node['idx'])
    fp_exp = fingerprint_from_structure(
        structure=s,
        kind='morgan',
        spec=spec,
        atomic_properties=props,
        emit_from=[12, 13, 15],
        output='sparse_counts',
    )

    assert fp_reg == fp_exp


def test_emit_from_skeleton_includes_donors() -> None:
    spec = MorganSpec(radius=1, use_bond_types=True, use_chirality=False)
    props = ['atom_type', 'Z', 'degree', 'num_hs', 'charge', 'in_ring']

    s = _S(_toy_graph())
    fp_reg = fingerprint_from_structure(
        structure=s,
        kind='morgan',
        spec=spec,
        atomic_properties=props,
        emit_from='skeleton',
        output='sparse_counts',
    )

    fp_exp = fingerprint_from_structure(
        structure=s,
        kind='morgan',
        spec=spec,
        atomic_properties=props,
        emit_from=[10, 11, 14],  # skeleton+donor original idx
        output='sparse_counts',
    )

    assert fp_reg == fp_exp


def test_emit_from_all_matches_none() -> None:
    spec = MorganSpec(radius=1, use_bond_types=True, use_chirality=False)
    props = ['atom_type', 'Z', 'degree', 'num_hs', 'charge', 'in_ring']

    s = _S(_toy_graph())
    fp_reg = fingerprint_from_structure(
        structure=s,
        kind='morgan',
        spec=spec,
        atomic_properties=props,
        emit_from='all',
        output='sparse_counts',
    )

    fp_none = fingerprint_from_structure(
        structure=s,
        kind='morgan',
        spec=spec,
        atomic_properties=props,
        emit_from=None,
        output='sparse_counts',
    )

    assert fp_reg == fp_none
