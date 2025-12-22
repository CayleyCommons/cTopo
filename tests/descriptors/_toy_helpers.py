from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from ctopo.core.atom_types import AtomType


@dataclass
class _S:
    G: nx.Graph


def _toy_graph() -> nx.Graph:
    """Build a small graph with skeleton, donor, and substituent atoms."""
    G = nx.Graph()

    # Node ids are not required to be 0..n-1 for the view maker, but we keep them simple here.
    # idx stores the original atom index (for mapping explicit emit_from lists).
    # Atom types:
    # 0: skeleton, 1: donor, 2-3: substituents, 4: skeleton, 5: substituent
    nodes = {
        0: dict(idx=10, atom_type=int(AtomType.SKELETON), Z=6, degree=2, num_hs=0, charge=0, aromatic=0, in_ring=0),
        1: dict(idx=11, atom_type=int(AtomType.DONOR), Z=7, degree=2, num_hs=1, charge=0, aromatic=0, in_ring=0),
        2: dict(idx=12, atom_type=int(AtomType.SUBSTITUENT), Z=8, degree=1, num_hs=0, charge=-1, aromatic=0, in_ring=0),
        3: dict(idx=13, atom_type=int(AtomType.SUBSTITUENT), Z=6, degree=1, num_hs=3, charge=0, aromatic=0, in_ring=0),
        4: dict(idx=14, atom_type=int(AtomType.SKELETON), Z=6, degree=2, num_hs=0, charge=1, aromatic=0, in_ring=0),
        5: dict(idx=15, atom_type=int(AtomType.SUBSTITUENT), Z=9, degree=1, num_hs=0, charge=0, aromatic=0, in_ring=0),
    }
    for n, d in nodes.items():
        G.add_node(n, **d)

    # Edges: 0-1-4 is skeleton/donor backbone; 1-2 and 0-3 and 4-5 are substituents
    # bond_code values are arbitrary integers for test clarity.
    edges = [
        (0, 1, dict(idx=0, bond_code=2)),
        (1, 4, dict(idx=1, bond_code=2)),
        (1, 2, dict(idx=2, bond_code=7)),  # donor-sub (should be considered substituent-side)
        (0, 3, dict(idx=3, bond_code=7)),  # skel-sub
        (4, 5, dict(idx=4, bond_code=7)),  # skel-sub
    ]
    for u, v, d in edges:
        G.add_edge(u, v, **d)

    return G
