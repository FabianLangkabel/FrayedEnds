"""
Benzene: MRA-DMRG orbital refinement of the pi space for the S0, T1 and S1 states, starting from MRA Hartree-Fock
orbitals

1. NWChem SCF in a Gaussian basis, the occupied orbitals are localized (Pipek-Mezey)
2. MRA Hartree-Fock (MADNESS SCF solver) started from the NWChem orbitals
3. Active space: the occupied pi orbitals of MRA-HF and pi* virtuals of NWChem, which are projected onto
   the virtual space of MRA-HF and orthonormalized. sigma and pi orbitals are distinguished by their parity
   with respect to the molecular plane, valence pi* orbitals are selected by their weight in the minimal basis.
4. Spin-adapted DMRG (block2) in the active space and MRA orbital refinement of the core and active orbitals,
   iterated until the energy is converged

usage: python benzene_pi_mra_hf_dmrg.py [S0|T1|S1|SA]
   S0, T1, S1: state-specific refinement for the ground state (1 1A1g), the lowest triplet (1 3B1u) or the first
               excited singlet state (1 1B2u)
   SA:         state-averaged refinement, RDMs averaged over S0, T1 and S1 with equal weights
In every macro iteration the energies of all three states are computed in the current orbitals. The orbitals are
spin-restricted for all states: the refinement uses the spin-summed RDMs of the spin-adapted DMRG wave functions.
"""

import json
import os
import sys
from time import time

import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

import frayedends as fe

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
state = sys.argv[1] if len(sys.argv) > 1 else "S0"  # "S0", "T1", "S1" (state-specific) or "SA" (state-averaged)
n_threads = int(os.environ.get("NTHREADS", 8))  # threads for MADNESS and block2

# weights of the states in the RDMs that are used for the orbital refinement
state_weights = {
    "S0": {"S0": 1.0},
    "T1": {"T1": 1.0},
    "S1": {"S1": 1.0},
    "SA": {"S0": 1.0 / 3.0, "T1": 1.0 / 3.0, "S1": 1.0 / 3.0},
}[state]
# DMRG calculations: (2S, number of roots, labels of the roots)
dmrg_sectors = [(0, 2, ["S0", "S1"]), (2, 1, ["T1"])]

geometry = """
C    1.39640000   0.00000000   0.00000000
C    0.69820000   1.20931787   0.00000000
C   -0.69820000   1.20931787   0.00000000
C   -1.39640000   0.00000000   0.00000000
C   -0.69820000  -1.20931787   0.00000000
C    0.69820000  -1.20931787   0.00000000
H    2.47950000   0.00000000   0.00000000
H    1.23975000   2.14730999   0.00000000
H   -1.23975000   2.14730999   0.00000000
H   -2.47950000   0.00000000   0.00000000
H   -1.23975000  -2.14730999   0.00000000
H    1.23975000  -2.14730999   0.00000000
"""  # angstrom


basis = "sto-3g"  # Gaussian basis of the NWChem calculation (initial guess for MRA-HF and source of the pi* orbitals)
nwchem_command = "nwchem"  # e.g. "mpirun -np 8 nwchem"
nwchem_localize = "pm"  # localization of the occupied NWChem orbitals ("pm", "boys", "ibo" or None for canonical)

box_size = 50.0  # half box length L (bohr)
wavelet_order = 7
madness_thresh = 1.0e-6
eprec = 1.0e-6  # smoothing of the nuclear potential

hf_econv = 1.0e-6
hf_maxiter = 30

n_pi_orbitals = 6  # one p orbital perpendicular to the ring per carbon atom -> 3 pi + 3 pi*

dmrg_bond_dim = 100  # exact for 6 orbitals
dmrg_sweeps = 10
max_macro_iterations = 30
energy_conv = 1.0e-5  # convergence of the (weighted) DMRG energy between two macro iterations
refine_opt_thresh = 1.0e-3  # convergence threshold of the orbital refinement (largest residual)
refine_occ_thresh = 1.0e-3  # orbitals with smaller occupation are not refined
refine_maxiter = 1  # orbital updates per macro iteration
refine_core = True  # refine the sigma (core) orbitals as well

output_dir = f"benzene_pi_{state}"


def save_orbitals(path, core, active):
    os.makedirs(path, exist_ok=True)
    for i, orb in enumerate(core):
        orb.save_to_file(os.path.join(path, f"core_{i}.fe"))
    for i, orb in enumerate(active):
        orb.save_to_file(os.path.join(path, f"active_{i}.fe"))


# reordering for dmrg
def reorder_active(driver, active, h1, g2, method="fiedler"):
    idx = driver.orbital_reordering(h1, g2, method=method)
    return [active[i] for i in idx], h1[np.ix_(idx, idx)], g2[np.ix_(idx, idx, idx, idx)]


def new_driver(spin):
    driver = DMRGDriver(scratch=os.path.join(output_dir, "dmrg_tmp"), symm_type=SymmetryTypes.SU2, n_threads=n_threads)
    driver.initialize_system(n_sites=n_pi_orbitals, n_elec=n_pi_orbitals, spin=spin)
    return driver


def solve_states(h1, g2, c, tag):
    """Spin-adapted DMRG for S0, S1 (two singlet roots) and T1: energies and spin-summed RDMs of every state."""
    energies, rdm1, rdm2 = {}, {}, {}
    for spin, nroots, labels in dmrg_sectors:
        driver = new_driver(spin)
        mpo = driver.get_qc_mpo(h1e=h1, g2e=g2, ecore=c, iprint=0)
        ket = driver.get_random_mps(tag=f"{tag}_2S{spin}", bond_dim=dmrg_bond_dim, nroots=nroots)
        e = driver.dmrg(
            mpo,
            ket,
            n_sweeps=dmrg_sweeps,
            bond_dims=[dmrg_bond_dim],
            noises=[1e-4] * 2 + [1e-5] * 2 + [0],
            thrds=[1e-10],
            iprint=0,
        )
        kets = [ket] if nroots == 1 else [driver.split_mps(ket, i, tag=f"{tag}_2S{spin}_{i}") for i in range(nroots)]
        for label, e_state, k in zip(labels, np.atleast_1d(e), kets):
            energies[label] = float(e_state)
            rdm1[label] = driver.get_1pdm(k)
            rdm2[label] = driver.get_2pdm(k).transpose(0, 1, 3, 2)  # block2 -> phys ordering of OrbitalRefinement
    return energies, rdm1, rdm2


os.makedirs(output_dir, exist_ok=True)
world = fe.MadWorld(ndims=3, L=box_size, k=wavelet_order, thresh=madness_thresh, n_threads=n_threads)

# ---------------------------------------------------------------------------
# 1. NWChem SCF
# ---------------------------------------------------------------------------
nwchem_prefix = fe.run_nwchem(
    geometry,
    basis=basis,
    name="benzene",
    workdir=os.path.join(output_dir, "nwchem"),
    nwchem_command=nwchem_command,
    localize=nwchem_localize,
)

converter = fe.NWChem_Converter(world)
converter.read_nwchem_file(nwchem_prefix)
nwchem_mos = converter.get_mos()
nwchem_occupancies = np.array(converter.get_occupancies())
nwchem_energies = np.array(converter.get_orbital_energies())
# the molecule is taken from the NWChem output to guarantee the same coordinate frame for all orbitals
molecule = converter.get_molecular_geometry(eprec=eprec)
del converter  # holds a second copy of all AOs and MOs


occupied_indices = [i for i, occ in enumerate(nwchem_occupancies) if occ > 0.0]
virtual_indices = [i for i, occ in enumerate(nwchem_occupancies) if occ == 0.0]
print(f"NWChem: {len(occupied_indices)} occupied and {len(virtual_indices)} virtual orbitals")

# ---------------------------------------------------------------------------
# 2. MRA Hartree-Fock, started from the occupied NWChem orbitals
# ---------------------------------------------------------------------------
start_time = time()
hf = fe.HartreeFock(
    world,
    molecule,
    initial_orbitals=[nwchem_mos[i] for i in occupied_indices],
    initial_orbital_energies=nwchem_energies[occupied_indices],
    econv=hf_econv,
    maxiter=hf_maxiter,
    localize_result="new",
)
hf_energy = hf.solve(redirect_filename=os.path.join(output_dir, "hartree_fock.log"))
hf_orbitals = hf.get_orbitals()
hf_orbital_energies = hf.get_orbital_energies()
Vnuc = hf.get_vnuc()
nuclear_repulsion = hf.get_nuclear_repulsion()
print(f"MRA-HF energy: {hf_energy:.10f}")
print(f"MRA-HF time: {time() - start_time:.2f} s")

save_orbitals(os.path.join(output_dir, "hf_nw_orbs"), hf_orbitals, [])

# ---------------------------------------------------------------------------
# 3. Active space: pi orbitals of MRA-HF + projected pi* orbitals of NWChem
# ---------------------------------------------------------------------------
parity_occupied = fe.mirror_parity(world, hf_orbitals, molecule)
pi_occupied = [i for i, p in enumerate(parity_occupied) if p < 0.0]
core_indices = [i for i, p in enumerate(parity_occupied) if p >= 0.0]
print("\nMRA-HF orbitals (parity: +1 sigma, -1 pi)")
for i, (eps, p) in enumerate(zip(hf_orbital_energies, parity_occupied)):
    print(f"  {i:3d}  eps = {eps: .6f}  parity = {p: .4f}  {'pi' if p < 0.0 else ''}")

n_pi_virtual = n_pi_orbitals - len(pi_occupied)
nwchem_virtuals = [nwchem_mos[i] for i in virtual_indices]
parity_virtual = fe.mirror_parity(world, nwchem_virtuals, molecule)
pi_candidates = [j for j, p in enumerate(parity_virtual) if p < 0.0]
weights = fe.minimal_basis_weights(world, [nwchem_virtuals[j] for j in pi_candidates], hf.get_minimal_basis())
ranking = np.argsort(-weights)
pi_virtual = sorted(pi_candidates[r] for r in ranking[:n_pi_virtual])

print("\nNWChem pi-type virtuals (selection by minimal basis weight)")
for r, j in enumerate(pi_candidates):
    mark = "selected" if j in pi_virtual else ""
    i = virtual_indices[j]
    print(
        f"  MO {i:3d}  eps = {nwchem_energies[i]: .6f}  parity = {parity_virtual[j]: .4f}  weight = {weights[r]:.4f}  {mark}"
    )

pi_star, projection_info = fe.project_virtual_orbitals(world, hf_orbitals, [nwchem_virtuals[j] for j in pi_virtual])
if len(pi_star) != n_pi_virtual:
    raise RuntimeError("Projection onto the MRA-HF virtual space removed pi* orbitals.")
print("\nProjected pi* orbitals")
for j, norm, overlap in zip(pi_virtual, projection_info["projected_norms"], projection_info["overlap_with_input"]):
    print(
        f"  MO {virtual_indices[j]:3d}  norm after projection = {norm:.6f}  overlap with NWChem orbital = {overlap:.6f}"
    )

core = [hf_orbitals[i] for i in core_indices]
active = [hf_orbitals[i] for i in pi_occupied] + pi_star
n_active_electrons = 2 * len(pi_occupied)
print(f"\nActive space: {len(active)} orbitals, {n_active_electrons} electrons, {len(core)} frozen core orbitals")
save_orbitals(os.path.join(output_dir, "initial_orbitals"), core, active)

# ---------------------------------------------------------------------------
# 4. DMRG + MRA orbital refinement
# ---------------------------------------------------------------------------
integrals = fe.Integrals(world)
start_time = time()
c, h1, g2 = integrals.compute_effective_hamiltonian(core, active, Vnuc, nuclear_repulsion, g_ordering="chem")
print(f"time integrals: {time() - start_time:.2f} s")

history = []  # energies of S0, T1 and S1 and the weighted energy in every macro iteration
converged = False
for iteration in range(max_macro_iterations):
    start_time = time()
    active, h1, g2 = reorder_active(new_driver(0), active, h1, g2, method="fiedler")
    energies, rdm1_states, rdm2_states = solve_states(h1, g2, c, tag=f"it{iteration}")
    rdm1 = sum(w * rdm1_states[label] for label, w in state_weights.items())
    rdm2 = sum(w * rdm2_states[label] for label, w in state_weights.items())
    energies["weighted"] = sum(w * energies[label] for label, w in state_weights.items())
    history.append(energies)
    print(
        f"Macro iteration {iteration}: "
        + "  ".join(f"E({label}) = {energies[label]:.10f}" for label in ("S0", "T1", "S1", "weighted"))
        + f"  occupations = {np.round(np.diag(rdm1), 4)}",
        flush=True,
    )
    print(f"time dmrg: {time() - start_time:.2f} s")
    with open(os.path.join(output_dir, "energies.json"), "w") as f:
        json.dump({"state": state, "hf_energy": hf_energy, "dmrg_energies": history}, f, indent=2)
    if iteration > 0 and abs(history[-1]["weighted"] - history[-2]["weighted"]) < energy_conv and converged:
        break

    start_time = time()
    opti = fe.OrbitalRefinement(world, Vnuc, nuclear_repulsion, orthonormalization_method="cd")
    core, active, converged = opti.refine_orbitals(
        orbitals=[core, active],
        rdm1=rdm1,
        rdm2=rdm2,
        opt_thresh=refine_opt_thresh,
        occ_thresh=refine_occ_thresh,
        maxiter=refine_maxiter,
        refine_core=refine_core,
        redirect_filename=os.path.join(output_dir, f"refinement_{iteration}.log"),
    )
    c, h1, g2 = opti.get_effective_hamiltonian(g_ordering="chem")
    print(f"time refinement: {time() - start_time:.2f} s", flush=True)

save_orbitals(os.path.join(output_dir, "refined_orbitals"), core, active)

eV = 27.211386246
print(f"\nSummary ({state} orbitals)")
print(f"  MRA-HF energy: {hf_energy:.10f}")
for label in ("S0", "T1", "S1"):
    e0, e1 = history[0][label], history[-1][label]
    gap = (e1 - history[-1]["S0"]) * eV
    print(f"  {label}: DMRG energy (HF orbitals) = {e0:.10f}   refined = {e1:.10f}   E - E(S0) = {gap:.3f} eV")

fe.cleanup(globals())
