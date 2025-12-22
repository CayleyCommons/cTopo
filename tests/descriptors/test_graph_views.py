from __future__ import annotations

from ctopo.descriptors.graph_views import make_graph_view
from ctopo.core.atom_types import AtomType

from _toy_helpers import _toy_graph


def test_make_graph_view_relabels_and_preserves_idx() -> None:
    G = _toy_graph()
    V, old_to_new, new_to_old = make_graph_view(G, view='skeleton_alpha_substituents')

    # Relabeled 0..n-1
    assert set(V.nodes()) == set(range(V.number_of_nodes()))

    # idx attribute is preserved (original atom indices)
    idxs = {V.nodes[n]['idx'] for n in V.nodes()}
    assert idxs.issuperset({10, 11, 14})  # skeleton/donor backbone always present

    # Skeleton alpha-substituents should include at least one substituent
    types = {int(V.nodes[n]['atom_type']) for n in V.nodes()}
    assert int(AtomType.SUBSTITUENT) in types

    # Mappings are inverse
    for old, new in old_to_new.items():
        assert new_to_old[new] == old
