# Orbital refinement with pair ansaetze (SPA, UpCCGD) for the linear H4 chain (interatomic distance 1.0 Angstrom).
#
# SPA and UpCCGD in the hard-core boson representation are pair (seniority-zero) wave functions. In contrast to FCI or
# DMRG, their energy is not invariant under rotations among the active orbitals. The orbital refinement makes the
# energy stationary only with respect to changes of the space spanned by the orbitals, so the rotations within this
# space have to be optimized in addition. In every macro iteration, this example therefore
#   1. optimizes the rotations among the active orbitals for the given circuit (tequila optimize_orbitals, which works
#      in the small space of the active orbitals and is cheap),
#   2. rotates the MRA orbitals accordingly and recomputes the Hamiltonian,
#   3. computes the energy and the RDMs of the circuit and refines the orbitals.
# Without step 1, the energy rises again after the first macro iteration and converges to a higher value.
import numpy as np
import tequila as tq

import frayedends as fe
from frayedends.tequila_interface import TequilaInterface

geom = "H 0.0 0.0 0.0\nH 0.0 0.0 1.0\nH 0.0 0.0 2.0\nH 0.0 0.0 3.0"  # Angstrom
n_orbitals, n_electrons = 4, 4
econv, maxiter = 1.0e-5, 10

world = fe.MadWorld(ndims=3, thresh=1e-6)
pno = fe.MadPNO(world, geom, units="angstrom", n_orbitals=n_orbitals)  # initial guess
Vnuc, e_nuc = pno.get_nuclear_potential(), pno.get_nuclear_repulsion()
edges = pno.get_spa_edges()  # electron pairs of the SPA circuit
guess = pno.get_orbitals()
del pno


def optimize_active_rotations(h1, g2, c, method, **kwargs):
    """Rotation matrix U (new orbitals = old orbitals @ U) that minimizes the energy of the circuit."""
    mol = TequilaInterface(one_body_integrals=h1, two_body_integrals=g2, constant_term=c, n_electrons=n_electrons).mol
    U = mol.make_ansatz(name="hcb-" + method, **kwargs)
    opt = tq.quantumchemistry.optimize_orbitals(molecule=mol, circuit=U, use_hcb=True, silent=True)
    return np.array(opt.mo_coeff)


results = {}
for method in ["spa", "upccgd"]:
    kwargs = {"edges": edges} if method == "spa" else {}
    integrals = fe.Integrals(world)
    orbs = integrals.orthonormalize(orbitals=guess)
    c, h1, g2 = integrals.compute_effective_hamiltonian([], orbs, Vnuc, e_nuc, g_ordering="chem")

    energies = []
    for iteration in range(maxiter):
        # 1. + 2. optimize the rotations among the active orbitals and rotate the MRA orbitals
        rotation = optimize_active_rotations(h1, g2, c, method, **kwargs)
        orbs = integrals.transform(orbs, rotation)
        c, h1, g2 = integrals.compute_effective_hamiltonian([], orbs, Vnuc, e_nuc, g_ordering="chem")

        # 3. energy and RDMs of the circuit in the rotated orbitals, then orbital refinement
        mol = TequilaInterface(one_body_integrals=h1, two_body_integrals=g2, constant_term=c, n_electrons=n_electrons)
        rdm1, rdm2, energy = mol.compute_rdms(method=method, **kwargs)
        energies.append(energy)
        print(f"{method} iteration {iteration} energy {energy:+.8f}", flush=True)
        if iteration > 0 and abs(energies[-1] - energies[-2]) < econv:
            break

        opt = fe.OrbitalRefinement(world, Vnuc, e_nuc)
        _, orbs, conv = opt.refine_orbitals([[], orbs], rdm1, rdm2)
        c, h1, g2 = opt.get_effective_hamiltonian(g_ordering="chem")
        del opt
    results[method] = energies[-1]
    del integrals

for method, energy in results.items():
    print(f"{method}: refined energy {energy:+.8f}")

fe.cleanup(globals())
