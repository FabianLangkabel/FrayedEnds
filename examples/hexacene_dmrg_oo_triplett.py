"""
Hexacene: MRA-DMRG orbital refinement of the pi space, starting from MRA Hartree-Fock orbitals

1. NWChem SCF in a Gaussian basis
2. MRA Hartree-Fock (MADNESS SCF solver) started from the NWChem orbitals
3. Active space: the occupied pi orbitals of MRA-HF and pi* virtuals of NWChem, which are projected onto
   the virtual space of MRA-HF and orthonormalized. sigma and pi orbitals are distinguished by their parity
   with respect to the molecular plane, valence pi* orbitals are selected by their weight in the minimal basis.
4. DMRG (block2) in the active space and MRA orbital refinement of the core and active orbitals,
   iterated until the energy is converged
"""

import json
import os
from time import time

import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

import frayedends as fe

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

total_start = time()
geometry = """
C     -7.373375    0.707073    0.000000
C     -7.373375   -0.707073    0.000000
H     -8.316769   -1.246130    0.000000
H     -8.316769    1.246130    0.000000
C     -6.181007    1.402359    0.000000
C     -6.181007   -1.402359    0.000000
C     -4.938109    0.718996    0.000000
C     -4.938109   -0.718996    0.000000
H     -6.179284    2.489911    0.000000
H     -6.179284   -2.489911    0.000000
C     -3.697422    1.402780    0.000000
C     -3.697422   -1.402780    0.000000
C     -2.479315    0.727408    0.000000
C     -2.479315   -0.727408    0.000000
H     -3.700526    2.491010    0.000000
H     -3.700526   -2.491010    0.000000
C     -1.229341    1.408048    0.000000
C     -1.229341   -1.408048    0.000000
C      0.000000    0.733735    0.000000
C      0.000000   -0.733735    0.000000
H     -1.231922    2.495996    0.000000
H     -1.231922   -2.495996    0.000000
C      1.229341    1.408048    0.000000
C      1.229341   -1.408048    0.000000
C      2.479315    0.727408    0.000000
C      2.479315   -0.727408    0.000000
H      1.231923    2.495996    0.000000
H      1.231923   -2.495996    0.000000
C      3.697422    1.402780    0.000000
C      3.697422   -1.402780    0.000000
C      4.938108    0.718996    0.000000
C      4.938108   -0.718996    0.000000
H      3.700527    2.491010    0.000000
H      3.700527   -2.491010    0.000000
C      6.181007    1.402359    0.000000
C      6.181007   -1.402359    0.000000
C      7.373375    0.707073    0.000000
C      7.373375   -0.707073    0.000000
H      6.179284    2.489911    0.000000
H      6.179284   -2.489911    0.000000
H      8.316769    1.246130    0.000000
H      8.316769   -1.246130    0.000000
"""  # angstrom

basis = "sto-3g"  # Gaussian basis of the NWChem calculation (initial guess for MRA-HF and source of the pi* orbitals)
nwchem_command = "nwchem"  # e.g. "mpirun -np 8 nwchem"

box_size = 50.0  # half box length L (bohr)
wavelet_order = 7
madness_thresh = 1.0e-6
eprec = 1.0e-6 # smoothing of the nuclear potential

hf_econv = 1.0e-6
hf_maxiter = 30

n_pi_orbitals = 26  # one p orbital perpendicular to the ring per carbon atom -> 3 pi + 3 pi*

dmrg_bond_dims = [250, 500, 1000, 1500] 
dmrg_sweeps = 10
max_macro_iterations = 20
dmrg_stack_mem = 8 << 30
energy_conv = 1.0e-5  # convergence of the DMRG energy between two macro iterations
refine_opt_thresh = 1.0e-3  # convergence threshold of the orbital refinement (largest residual)
refine_occ_thresh = 1.0e-3  # orbitals with smaller occupation are not refined

output_dir = "hexacene_pi"
input_dir = "/hpc/gpfs2/home/u/scharfti/exc_dir/job_10290599/hexacene_pi"

def save_orbitals(path, core, active):
    os.makedirs(path, exist_ok=True)
    for i, orb in enumerate(core):
        orb.save_to_file(os.path.join(path, f"core_{i}.fe"))
    for i, orb in enumerate(active):
        orb.save_to_file(os.path.join(path, f"active_{i}.fe"))

def load_orbitals(path, name):
    result = []
    didntbreakyet = True
    i = 0
    while didntbreakyet:
        filename = os.path.join(path, f"{name}{i}.fe")
        try:
            result.append(fe.SavedFct3D(filename))
            i += 1
        except:
            didntbreakyet = False
    return result
            
def reorder_active(driver, active, h1, g2, method="fiedler"):
    idx = driver.orbital_reordering(h1, g2, method=method)
    return [active[i] for i in idx], h1[np.ix_(idx, idx)], g2[np.ix_(idx, idx, idx, idx)]


os.makedirs(output_dir, exist_ok=True)
world = fe.MadWorld(ndims=3, L=box_size, k=wavelet_order, thresh=madness_thresh)

# ---------------------------------------------------------------------------
# 1. Load NWChem results
# ---------------------------------------------------------------------------
nwchem_prefix = os.path.join(input_dir, "nwchem/hexacene")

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
# 2. Load HF results
# ---------------------------------------------------------------------------

hf_orbitals = load_orbitals(os.path.join(input_dir, "hf_nw_orbs"), "core_")
hf_energy = -994.2626372900
Vnuc = molecule.get_vnuc(world)
nuclear_repulsion = molecule.get_nuclear_repulsion()


# ---------------------------------------------------------------------------
# 3. Active space: pi orbitals of MRA-HF + projected pi* orbitals of NWChem
# ---------------------------------------------------------------------------
parity_occupied = fe.mirror_parity(world, hf_orbitals, molecule)
pi_occupied = [i for i, p in enumerate(parity_occupied) if p < 0.0]
core_indices = [i for i, p in enumerate(parity_occupied) if p >= 0.0]
print("\nMRA-HF orbitals (parity: +1 sigma, -1 pi)")
for i, p in enumerate(parity_occupied):
    print(f"  {i:3d}  parity = {p: .4f}  {'pi' if p < 0.0 else ''}")

n_pi_virtual = n_pi_orbitals - len(pi_occupied)
nwchem_virtuals = [nwchem_mos[i] for i in virtual_indices]
parity_virtual = fe.mirror_parity(world, nwchem_virtuals, molecule)
pi_virtual = [j for j, p in enumerate(parity_virtual) if p < 0.0]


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

# ---------------------------------------------------------------------------
# 4. DMRG + MRA orbital refinement
# ---------------------------------------------------------------------------
integrals = fe.Integrals(world)
start_time = time()
c, h1, g2 = integrals.compute_effective_hamiltonian(core, active, Vnuc, nuclear_repulsion, g_ordering="chem")
print(f"Time for computing integrals: {time() - start_time:.2f} seconds")


energies = []
current = 0.0
for iteration in range(max_macro_iterations):
    dmrg_start = time()
    driver = DMRGDriver(scratch=os.path.join(output_dir, "dmrg_tmp"), symm_type=SymmetryTypes.SU2, stack_mem=dmrg_stack_mem)
    driver.initialize_system(n_sites=len(active), n_elec=n_active_electrons, spin=2)

    active, h1, g2 = reorder_active(driver, active, h1, g2, method="fiedler")
    mpo = driver.get_qc_mpo(h1e=h1, g2e=g2, ecore=c, iprint=0)
    ket = driver.get_random_mps(tag=f"GS{iteration}", bond_dim=dmrg_bond_dims[0], nroots=1)
    for bond_dim in dmrg_bond_dims:  # ket is optimized in place -> initial guess for the next bond dimension
        start_time = time()
        energy = driver.dmrg(
            mpo,
            ket,
            n_sweeps=dmrg_sweeps,
            bond_dims=[bond_dim],
            noises=[1e-4] * 2 + [1e-5] * 2 + [0],
            thrds=[1e-10],
            iprint=0,
        )
        discarded_weight = driver.get_dmrg_results()[1][-1]
        print(f"  M = {bond_dim:5d}: DMRG energy = {energy:.10f}  discarded weight = {discarded_weight:.2e}  time = {time() - start_time:.2f} seconds")
    rdm1 = driver.get_1pdm(ket)
    rdm2 = driver.get_2pdm(ket).transpose(0, 1, 3, 2)  # block2 -> phys ordering of OrbitalRefinement
    np.savez(os.path.join(output_dir, f"rdms_{iteration}.npz"), rdm1=rdm1, rdm2=rdm2)
    energies.append(energy)
    print(f"Macro iteration {iteration}: DMRG energy = {energy:.10f}  occupations = {np.round(np.diag(rdm1), 4)} total dmrg time = {time() - dmrg_start:.2f} seconds")

    if iteration > 0 and abs(energy - current) < energy_conv and converged:
        break
    current = energy

    start_time = time()
    opti = fe.OrbitalRefinement(world, Vnuc, nuclear_repulsion, orthonormalization_method="cd")
    core, active, converged = opti.refine_orbitals(
        orbitals=[core, active],
        rdm1=rdm1,
        rdm2=rdm2,
        opt_thresh=refine_opt_thresh,
        occ_thresh=refine_occ_thresh,
        maxiter=1,
        refine_core=True,
        redirect_filename=os.path.join(output_dir, f"refinement_{iteration}.log"),
    )
    c, h1, g2 = opti.get_effective_hamiltonian(g_ordering="chem")
    print(f"Time for orbital refinement: {time() - start_time:.2f} seconds")
    save_orbitals(os.path.join(output_dir, "current_orbitals"), core, active)

print("\nSummary")
print(f"  MRA-HF energy:              {hf_energy:.10f}")
print(f"  DMRG energy (HF orbitals):  {energies[0]:.10f}")
print(f"  DMRG energy (refined):      {energies[-1]:.10f}")
with open(os.path.join(output_dir, "energies.json"), "w") as f:
    json.dump({"hf_energy": hf_energy, "dmrg_energies": energies}, f, indent=2)


total_end = time()
print(f"\nTotal runtime: {total_end - total_start:.2f} seconds")
fe.cleanup(globals())
