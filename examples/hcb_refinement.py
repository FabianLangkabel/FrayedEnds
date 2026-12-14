import numpy as np
import sunrise as sun

import frayedends as fe


def solve(world, geometry, n_active, n_core, method="spa", maxiter=10):
    molgeom = fe.MolecularGeometry(geometry, units="angstrom")
    n_active_electrons = molgeom.n_electrons - molgeom.n_core_electrons

    madpno = fe.MadPNO(world, geometry, units="angstrom", n_orbitals=n_active + n_core)
    orbitals = madpno.get_orbitals()
    edges = madpno.get_spa_edges()
    vnuc = madpno.get_nuclear_potential()
    nuclear_repulsion = madpno.get_nuclear_repulsion()

    integrals = fe.Integrals(world)
    orbitals = integrals.orthonormalize(orbitals=orbitals)
    core = orbitals[:n_core]
    active = orbitals[n_core:]
    c, h1, g2 = integrals.compute_effective_hamiltonian(
        core, active, vnuc, nuclear_repulsion, g_ordering="chem"
    )

    current_energy = 0.0
    for iteration in range(maxiter):

        if method == "fci":
            solver = fe.PySCFInterface(
                one_body_integrals=h1,
                two_body_integrals=g2,
                constant_term=c,
                frozen_core=False,
                n_electrons=n_active_electrons,
            )
            rdm1, rdm2, energy = solver.compute_rdms(
                method="fci", return_energy=True, use_hcb=True
            )
        elif method == "spa":
            molecule = sun.Molecule(
                geometry=geometry,
                one_body_integrals=h1,
                two_body_integrals=g2,
                constant_term=c,
                frozen_core=False,
                n_electrons=n_active_electrons,
            )
            initial_guess = np.eye(molecule.n_orbitals)
            opt = sun.SPAFP.run_spa(
                mol=molecule,
                edges=edges,
                grouping=edges,
                initial_guess=initial_guess,
            )
            active = integrals.transform(active, opt.mo_coeff)
            angles, energy = sun.SPAFP.spa_solve_graph(opt.molecule, edges)
            rdm1, rdm2 = sun.SPAFP.spa_rdms_bosonic(edges, angles, molecule.n_orbitals)
        else:
            raise ValueError("method must be 'spa' or 'fci'")

        print(f"iteration {iteration}: energy {energy:+.10f}")
        if np.isclose(energy, current_energy, atol=1.0e-4, rtol=0.0):
            break
        current_energy = energy

        refinement = fe.OrbitalRefinement(world, vnuc, nuclear_repulsion, use_hcb=True, orthonormalization_method="mixed", degeneracy_tol=5e-4)
        if n_core:
            core, active = refinement.get_orbitals(
                orbitals=[core, active],
                rdm1=rdm1,
                rdm2=rdm2,
                opt_thresh=0.001,
                occ_thresh=0.001,
            )
        else:
            active = refinement.get_orbitals(
                orbitals=active,
                rdm1=rdm1,
                rdm2=rdm2,
                opt_thresh=0.001,
                occ_thresh=0.001,
            )

        c, h1, g2 = integrals.compute_effective_hamiltonian(
            core, active, vnuc, nuclear_repulsion, g_ordering="chem"
        )


if __name__ == "__main__":
    # Examples of orbital refinement with the hardcore-boson (HCB) formulation.

    # ``optimize_basis_3D`` builds the full integrals and refines only active orbitals
    # `solve`` builds effective integrals instead and also refines active orbital

    # geometry can be given as an XYZ-format string or as a path to an XYZ file
    # many_body_method can be 'spa', 'fci', 'cisd' or 'ccsd'

    world = fe.MadWorld(ndims=3, thresh=1.0e-4)

    energy, orbitals, rdm1, rdm2 = fe.optimize_basis_3D(
        world=world,
        many_body_method="spa",
        geometry="H 0.0 0.0 -1.5\nBe 0.0 0.0 0.0\nH 0.0 0.0 1.5",
        orbitals="pno",
        use_hcb=True,
        econv=1.0e-2,
    )

    # solve(
    #     world,
    #     geometry="H 0.0 0.0 -1.5\nBe 0.0 0.0 0.0\nH 0.0 0.0 1.5",
    #     n_active=4,
    #     n_core=1,
    #     method="spa"
    # )
