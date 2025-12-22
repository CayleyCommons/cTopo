from rdkit import Chem

from ctopo.core.atom_types import AtomType
from ctopo.core.graph import mol_to_nx


def get_node_props(X):
    
    return (X['symbol'], X['degree'], X['charge'], X['num_hs'], X['aromatic'], X['in_ring'])


def test_mol_to_nx():

    mol = Chem.MolFromSmiles('c1ccc[nH+]c1C([O-])=O')
    assert mol is not None

    G = mol_to_nx(mol)

    assert G.number_of_nodes() == 9
    assert G.number_of_edges() == 9
    for i in range(G.number_of_nodes()):
        assert G.nodes[i]['atom_type'] == int(AtomType.UNDEFINED)

    X = G.nodes[4]
    assert get_node_props(X) == ('N', 3, 1, 1, True, True)

    X = G.nodes[7]
    assert get_node_props(X) == ('O', 1, -1, 0, False, False)


