import networkx as nx
import pytest

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from ctopo.core.graph import mol_to_nx
from ctopo.descriptors.atom_hashes import hash_components


def get_rdkit_like_invariants(mol):

    G = mol_to_nx(mol)
    node_idxs = sorted(G.nodes())
    pt = Chem.GetPeriodicTable()

    for idx in node_idxs:

        node = G.nodes[idx]
        a = mol.GetAtomWithIdx(node['idx'])
        delta_mass = a.GetMass() - pt.GetAtomicWeight(a.GetAtomicNum())
        node['delta_mass'] = int(delta_mass)

    props = ['Z', 'degree', 'num_hs', 'charge', 'delta_mass']
    bits = 32
    invariants = []

    for idx in node_idxs:
        
        node = G.nodes[idx]
        comps = [node[p] for p in props]
        comps_int = [int(v) for v in comps]
        invariants.append(hash_components(comps_int, bits))
    
    return invariants


def test_hash_against_rdkit():

    mol = Chem.MolFromSmiles('[NH3+][13CH2]C(=O)[O-]')
    rdkit = rdMolDescriptors.GetConnectivityInvariants(mol)
    ctopo = get_rdkit_like_invariants(mol)
    assert rdkit == ctopo


