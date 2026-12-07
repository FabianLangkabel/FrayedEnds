import time
from math import pi

import numpy as np
import sunrise as sun
import tequila as tq
from pyscf import fci

import frayedends as fe

# Parameter Configuration
molecule_name = "h4"
n_elec = 4 # Number of electrons
number_roots = 2 # Number of states (groundstate, 1. excited state, 2. excited state)
iterations = 10 # Number of iterations
box_size = 50.0 # Size of the simulation box
wavelet_order = 7  # Order of wavelet basis functions
madness_thresh = 1.0e-6 # Threshold for numerical precision of function representation
econv = 1.0e-4  # Energy convergence threshold (state-averaged energy)

geometry = f"H 0.0 0.0 -1.5\nH 0.0 0.0 -0.5\nH 0.0 0.0 0.5\nH 0.0 0.0 1.5\n"

molecule = fe.MolecularGeometry(geometry=geometry, units="angstrom")

world = fe.MadWorld(ndims=3, L=box_size, k=wavelet_order, thresh=madness_thresh)
integrals = fe.Integrals(world)

madpno = fe.MadPNO(world, geometry, units="angstrom", n_orbitals=4)
hf_orbs = madpno.get_hf_orbitals()

Vnuc = madpno.get_nuclear_potential()
nuclear_repulsion_energy = madpno.get_nuclear_repulsion()

# cis_start = time.perf_counter()
# cis_orbs_original = madpno.compute_cis(n_excitation=1)
# cis_end = time.perf_counter()
# cis_time = cis_end - cis_start
# print("Generating CIS took %.2f seconds" % cis_time)

cis_orbs_original =[]
for i in range(2):
    # cis_orbs_original[i].save_to_file(f"cis_orb{i}")
    cis_orbs_original.append(fe.SavedFct3D(f"cis_orb{i}"))

print("Orbitals loaded!")

print("Overlap of CIS orbitals to HF orbitals:\n", np.round(integrals.compute_overlap_integrals(hf_orbs, cis_orbs_original), 4))

# rotating the CIS orbitals to get a dominant orbital for the excitation

S_cis = integrals.compute_overlap_integrals(cis_orbs_original)
eigvals, eigvecs = np.linalg.eigh(S_cis)
s_tilde = np.sqrt(eigvals)

s_before = np.sqrt(np.diag(S_cis))
print("before: s =", s_before, " ||s||_1 =", s_before.sum(), " sum s^2 =", (s_before**2).sum())
print("after: s_tilde =", s_tilde, " ||s_tilde||_1 =", s_tilde.sum(), " sum s_tilde^2 =", (s_tilde**2).sum())

i_max = np.argmax(s_tilde)
i_min = 1 - i_max
print(f"dominant CIS-Orbital: {i_max}  with s_tilde = {s_tilde[i_max]:.4f}"
      f"  ({s_tilde[i_max]**2 * 100:.1f} % of excitation)")

# transform the HF orbitals and the CIS orbitals 
phi_x = integrals.transform(hf_orbs, eigvecs)
cis_orbs = integrals.transform(cis_orbs_original, eigvecs / s_tilde)

cis_dominant = cis_orbs[i_max]

print("Overlap of transformed CIS orbitals to HF orbitals:\n", np.round(integrals.compute_overlap_integrals(hf_orbs, [cis_dominant]), 4))

# ground state orbitals
orbitals = hf_orbs + [cis_dominant]

print("Overlap GS basis:\n", np.round(integrals.compute_overlap_integrals(orbitals), 4))

n_orbitals = len(orbitals)

for i in range(n_orbitals):
    world.cube_plot(f"orb{i}", orbitals[i], molecule, zoom=4.0)


# ------------- create Hamiltonian from ground state orbital set ------------------

G = integrals.compute_two_body_integrals(orbitals, ordering="chem").elems
T = integrals.compute_kinetic_integrals(orbitals)
V = integrals.compute_potential_integrals(orbitals, Vnuc)
h1 = T + V

cisolver = fci.direct_spin1.FCI()
cisolver = fci.addons.fix_spin_(cisolver, shift=1.0, ss=0)
e_roots, fcivecs = cisolver.kernel(h1, G, n_orbitals, n_elec, nroots=2)
fci_energy_0 = e_roots[0] + nuclear_repulsion_energy
fci_energy_1 = e_roots[1] + nuclear_repulsion_energy

mol = sun.Molecule(geometry=geometry, one_body_integrals=T + V, two_body_integrals=G, nuclear_repulsion=nuclear_repulsion_energy, transformation="ReorderedJordanWigner")
H_gs = mol.make_hamiltonian()

# ----------- SPA ground state with symmetric orthonormalized orbital set for projection -----------
print("\n=============== SPA Calculation GS ===============\n")

U = mol.make_ansatz(name="spa", edges=[(0,), (1, 2)]) # edges, left and right

guess = np.zeros((3, 3))

# Initial guess for SPA ground state: first edge bonding, second edge antibonding
# -> localizing electrons on left and right side of molecule
guess[0] = [1,  1, 0]    # occupied left
guess[1] = [1, -1, 0]    # occupied right
guess[2] = [0,  0, 1]    # CIS orbital 0

opt = sun.optimize_orbitals(molecule=mol, circuit=U, initial_guess=guess.T, silent=True)
mol = opt.molecule
H_gs = mol.make_hamiltonian()
print("SPA (optimized Orbitals):", opt.energy)

C = opt.molecule.integral_manager.orbital_coefficients
opt_orbitals = integrals.transform(orbitals, C)
print("Overlap of optimized orbitals: \n", np.round(integrals.compute_overlap_integrals(opt_orbitals), 4))

E = tq.ExpectationValue(U=U, H=H_gs)
result_gs = tq.minimize(E, silent=True)
circuit_gs = tq.simulate(U, result_gs.variables)

spa_energy_0 = result_gs.energy

print("------------------ SPA:  GS --------------------")
print(f"FCI Ground state: {fci_energy_0}")
print(f"SPA GS energy: {spa_energy_0}")
print("SPA/FCI error: {:+2.5f}".format(spa_energy_0 - fci_energy_0))
print(result_gs.variables)
# print(f"Ground State Circuit: {circuit_gs}")

gs_circuit = U.map_variables(result_gs.variables)

tq.circuit.export_to(gs_circuit, filename="gs_circuit.pdf")

# ----------------- SPA excited state ---------------------
ex_orbitals = [phi_x[i_max], cis_dominant, phi_x[i_min]]

print("Overlap ES basis:\n", np.round(integrals.compute_overlap_integrals(ex_orbitals), 4))

n_ex_orbitals = len(ex_orbitals)

for i in range(n_ex_orbitals):
    world.cube_plot(f"ex_orb{i}", ex_orbitals[i], molecule, zoom=4.0)


S_rot = integrals.compute_overlap_integrals(opt_orbitals, ex_orbitals)
print("S S^T (should be identity):\n", np.round(S_rot @ S_rot.T, 4))
rotation = mol.get_givens_circuit(S_rot)

print("\n=============== SPA Calculation ES ===============\n")
circuit_list = [gs_circuit]
constants = [5.0]

U_ex = mol.make_ansatz(name="spa", edges=[(0, 1), (2,)]) # 0: phi_x[1], 1: cis_x[1], 2: phi_x[0]

ti = fe.TequilaInterface(mol=mol)
E = ti.vqd_projection_method(
    H=H_gs,  # use ground state Hamiltonian and rotate the circuit into the different basis
    U=U_ex + rotation,
    circuit_list=circuit_list,
    constant_list=constants,
)
result_ex = tq.minimize(E, silent=True)
circuit_ex = tq.simulate(U_ex + rotation, result_ex.variables)

print("------------------ SPA without UR:  ES ------------------")
print(f"FCI Singlet excited state energy: {fci_energy_1}")
print(f"SPA Singlet excited state energy: {result_ex.energy}")
print("SPA/FCI error: {:+2.5f}".format(result_ex.energy - fci_energy_1))
print(result_ex.variables)
print(f"Excited State Circuit: {circuit_ex}")
print("Simulated Excited State Circuit in ES basis: ", tq.simulate(U_ex, result_ex.variables))

UR_ex = mol.UR(0, 1, (1.5) * pi)
UR_ex += mol.UR(1, 2, tq.Variable("R12") * pi)      

E = ti.vqd_projection_method(
    H=H_gs,  # use ground state Hamiltonian and rotate the circuit into the different basis
    U=U_ex + UR_ex + rotation,
    circuit_list=circuit_list,
    constant_list=constants,
)
result_ex = tq.minimize(E, silent=True)
circuit_ex = tq.simulate(U_ex + UR_ex + rotation, result_ex.variables)

spa_energy_1 = result_ex.energy 

print("------------------ SPA + UR:  ES ------------------")
print(f"FCI Singlet excited state energy: {fci_energy_1}")
print(f"SPA Singlet excited state energy: {spa_energy_1}")
print("SPA/FCI error: {:+2.5f}".format(spa_energy_1 - fci_energy_1))
print(result_ex.variables)
print(f"Excited State Circuit: {circuit_ex}")

ex_circuit = (U_ex + UR_ex + rotation).map_variables(result_ex.variables)

print("Simulated Excited State Circuit in ES basis: ", tq.simulate(U_ex + UR_ex, result_ex.variables))

tq.circuit.export_to(ex_circuit, filename="ex_circuit.pdf")


# ----------- Consistency Test for rotation -----------
print("\n=============== Consistency Test for rotation ===============\n")
H_check = mol.transform_orbitals(S_rot).make_hamiltonian()
E1 = tq.ExpectationValue(H=H_check, U=U_ex)
E2 = tq.ExpectationValue(H=H_gs, U=U_ex + rotation)
f1 = tq.compile(E1)
f2 = tq.compile(E2)
variables = {k: 1.0 for k in U_ex.extract_variables()}
print("Consistency Test difference: ", f1(variables) - f2(variables))


fe.cleanup(globals())




