from rdkit import Chem

from ctopo.core.atom_types import AtomType
from ctopo.core.ligand import ligand_from_mol


def test_ligand_partition():

    mol = Chem.MolFromSmiles("CNC(Cc1ccccc1)C(Cc1ccccc1)NC")
    assert mol is not None

    lig = ligand_from_mol(mol, donor_atoms=[1, 18])

    assert lig.donor_atoms == frozenset({1, 18})
    assert lig.skeleton_atoms == frozenset({2, 10})
    assert lig.substituent_atoms == frozenset(set(range(20)) - {1, 2, 10, 18})
    assert lig.denticity == 2

    for i in range(20):

        if i in (1, 18):
            correct_type = int(AtomType.DONOR)
        elif i in (2, 10):
            correct_type = int(AtomType.SKELETON)
        else:
            correct_type = int(AtomType.SUBSTITUENT)

        assert lig.G.nodes[i]["atom_type"] == correct_type


