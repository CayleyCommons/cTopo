from __future__ import annotations

from ctopo.descriptors.atom_hashes import atomic_invariants_from_graph
from ctopo.core.atom_types import AtomType

from _toy_helpers import _toy_graph


def test_atomic_properties_can_depend_on_atom_type() -> None:
    G = _toy_graph()

    # Global props: only Z
    inv_global = atomic_invariants_from_graph(G, properties=['Z'])

    # Per-type props: skeleton atoms also use charge
    inv_by_type = atomic_invariants_from_graph(
        G,
        properties={
            int(AtomType.SKELETON): ['Z', 'charge'],
            int(AtomType.DONOR): ['Z', 'charge'],
            int(AtomType.SUBSTITUENT): ['Z'],
        },
    )

    # Substituents should match global (only Z used)
    # Nodes 2,3,5 are substituents.
    for n in (2, 3, 5):
        assert inv_by_type[n] == inv_global[n]

    # Skeleton node 4 has charge=+1; should differ when charge is included.
    assert inv_by_type[4] != inv_global[4]
