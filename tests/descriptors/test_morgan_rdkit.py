import pytest

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, rdFingerprintGenerator

from ctopo.core.graph import mol_to_nx
from ctopo.descriptors.morgan import morgan_sparse_counts


@pytest.mark.parametrize('smiles', ['CCO', 'c1ccccc1', 'CC(=O)O', 'C[C@H](F)Cl', 'COc(cc1)ccc1[C@H]([NH3+])C(=O)[O-]'])
@pytest.mark.parametrize('include_chirality', [False, True])
@pytest.mark.parametrize('include_redundant', [False, True])
def test_morgan_matches_rdkit_generator_sparse_counts(smiles, include_chirality, include_redundant):
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)

    G = mol_to_nx(mol)

    # Use RDKit’s connectivity invariants to make this a strict compat check.
    inv = rdMolDescriptors.GetConnectivityInvariants(mol, includeRingMembership=True)
    inv = list(inv)

    ours = morgan_sparse_counts(
        G,
        radius=2,
        atom_invariants=inv,
        use_chirality=include_chirality,
        use_bond_types=True,
        include_redundant_environments=include_redundant,
    )

    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        includeChirality=include_chirality,
        useBondTypes=True,
        includeRedundantEnvironments=include_redundant,
    )
    fp = gen.GetSparseCountFingerprint(mol)
    rd = dict(fp.GetNonzeroElements())

    assert ours == rd


def test_chirality_toggle_behavior():
    # Enantiomers should match w/o chirality and differ with chirality.
    m1 = Chem.MolFromSmiles('C[C@H](F)Cl')
    m2 = Chem.MolFromSmiles('C[C@@H](F)Cl')
    Chem.AssignStereochemistry(m1, cleanIt=True, force=True)
    Chem.AssignStereochemistry(m2, cleanIt=True, force=True)

    G1, G2 = mol_to_nx(m1), mol_to_nx(m2)

    inv1 = list(rdMolDescriptors.GetConnectivityInvariants(m1, includeRingMembership=True))
    inv2 = list(rdMolDescriptors.GetConnectivityInvariants(m2, includeRingMembership=True))

    f1 = morgan_sparse_counts(G1, radius=2, atom_invariants=inv1, use_chirality=False)
    f2 = morgan_sparse_counts(G2, radius=2, atom_invariants=inv2, use_chirality=False)
    assert f1 == f2

    g1 = morgan_sparse_counts(G1, radius=2, atom_invariants=inv1, use_chirality=True)
    g2 = morgan_sparse_counts(G2, radius=2, atom_invariants=inv2, use_chirality=True)
    assert g1 != g2


