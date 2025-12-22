from __future__ import annotations

from ctopo.descriptors.morgan import morgan_sparse_counts

from _toy_helpers import _toy_graph
from ctopo.descriptors.atom_hashes import atomic_invariants_from_graph


def test_bit_info_schema_uses_edges_key() -> None:
    G = _toy_graph()
    inv = atomic_invariants_from_graph(G, properties=['Z', 'degree', 'num_hs', 'charge', 'atom_type'])

    bit_info = {}
    _ = morgan_sparse_counts(
        G,
        radius=1,
        atom_invariants=inv,
        use_chirality=False,
        use_bond_types=True,
        bit_info=bit_info,
    )

    assert bit_info  # should have something

    for fid, entries in bit_info.items():
        assert isinstance(entries, list)
        for e in entries:
            assert isinstance(e, dict)
            assert 'radius' in e
            assert 'center' in e
            assert 'nodes' in e
            assert 'edges' in e
            assert 'bonds' not in e
