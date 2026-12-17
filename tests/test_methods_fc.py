import numpy
import pytest
import tequila as tq
from pyscf import fci

import frayedends


# long test
def test_methods(orbitals="pno"):
    data = ("Li 0.0 0.0 0.0\nH 0.0 0.0 1.5", -8.001)
    geom, test_energy = data
    geom = geom.lower()
    world = frayedends.MadWorld(ndims=3, thresh=1.0e-4)
    for method in ["spa", "fci"]:
        energy, orbitals, rdm1, rdm2 = frayedends.optimize_basis_3D(
            world=world,
            many_body_method=method,
            geometry=geom,
            econv=1.0e-2,
            orbitals=orbitals,
        )
        assert numpy.isclose(energy, test_energy, atol=1.0e-3)
    del world


def test_hcb_refinement():
    geom = "H 0.0 0.0 -1.5\nBe 0.0 0.0 0.0\nH 0.0 0.0 1.5"
    expected_energies = {
        "spa": -15.788,
        "fci": -15.790,
        "ccsd": -15.790,
        "cisd": -15.790,
    }
    world = frayedends.MadWorld(ndims=3, thresh=1.0e-4)
    for method in ["spa", "fci", "ccsd", "cisd"]:
        energy, orbitals, rdm1, rdm2 = frayedends.optimize_basis_3D(
            world=world,
            many_body_method="fci",
            geometry=geom,
            orbitals="pno",
            use_hcb=True,
            econv=1.0e-2,
        )
        assert numpy.isclose(energy, expected_energies[method], atol=1.0e-3)
    del world
