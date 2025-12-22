from __future__ import annotations

from ctopo.descriptors.fingerprint import fingerprint_from_structure
from ctopo.descriptors.morgan import MorganSpec

from _toy_helpers import _S, _toy_graph


def test_bond_mode_substituent_only_differs_from_all() -> None:
    # With use_bond_types=True, changing fp bond codes should change the fingerprint
    # for this toy graph.
    spec = MorganSpec(radius=1, use_bond_types=True, use_chirality=False)
    props = ['atom_type', 'Z', 'degree', 'num_hs', 'charge', 'in_ring']

    s = _S(_toy_graph())

    fp_all = fingerprint_from_structure(
        structure=s,
        kind='morgan',
        spec=spec,
        atomic_properties=props,
        bond_mode='all',
        emit_from='skeleton',
        output='sparse_counts',
    )

    fp_sub = fingerprint_from_structure(
        structure=s,
        kind='morgan',
        spec=spec,
        atomic_properties=props,
        bond_mode='substituent_only',
        emit_from='skeleton',
        output='sparse_counts',
    )

    assert fp_all != fp_sub
