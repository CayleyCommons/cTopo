import pytest
from rdkit import Chem

from ctopo.core.atom_types import AtomType
from ctopo.core.complex import complex_from_mol


def test_complex_from_mol_no_metal():

    mol = Chem.MolFromSmiles('NCCN')
    assert mol is not None

    with pytest.raises(ValueError):
        complex_from_mol(mol, metal_atoms=[])


def test_complex_from_mol():

    mol = Chem.MolFromSmiles('[Pd+2]1(<-[Cl-])(<-N#CC)<-NCC(=O)[O-]->1')
    assert mol is not None

    cx = complex_from_mol(mol, metal_atoms=[0])

    assert cx.metal_atoms == frozenset({0})
    assert cx.donor_atoms == frozenset({1, 2, 5, 9})
    assert cx.skeleton_atoms == frozenset({6, 7})
    assert cx.substituent_atoms == frozenset({3, 4, 8})

    assert cx.G.nodes[0]['atom_type'] == int(AtomType.CENTER)
    for i in (1, 2, 5, 9):
        assert cx.G.nodes[i]['atom_type'] == int(AtomType.DONOR)
    for i in (6, 7):
        assert cx.G.nodes[i]['atom_type'] == int(AtomType.SKELETON)
    for i in (3, 4, 8):
        assert cx.G.nodes[i]['atom_type'] == int(AtomType.SUBSTITUENT)


