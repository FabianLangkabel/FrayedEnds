import numpy
import sunrise as sun

from ._frayedends_impl import SavedFct2D, SavedFct3D
from .atomicbasisprojector import AtomicBasisProjector
from .eigensolver import Eigensolver
from .integrals import Integrals
from .madpno import MadPNO
from .madworld import MadWorld
from .moleculargeometry import MolecularGeometry
from .orbitalrefinement import OrbitalRefinement
from .pyscf_interface import HAS_PYSCF
from .pyscf_interface import SUPPORTED_RDM_METHODS as PYSCF_METHODS
from .pyscf_interface import PySCFInterface
from .tequila_interface import HAS_TEQUILA
from .tequila_interface import SUPPORTED_RDM_METHODS as TEQUILA_METHODS
from .tequila_interface import TequilaInterface

SUPPORTED_RDM_METHODS = TEQUILA_METHODS + PYSCF_METHODS
AVAILABLE_RDM_METHODS = []

if HAS_TEQUILA:
    AVAILABLE_RDM_METHODS += TEQUILA_METHODS
if HAS_PYSCF:
    AVAILABLE_RDM_METHODS += PYSCF_METHODS


def optimize_basis_3D(
    world: MadWorld,
    Vnuc: SavedFct3D = None,
    n_electrons: int = None,
    nuclear_repulsion=0.0,
    geometry=None,
    n_orbitals=None,
    many_body_method="fci",
    orbitals=None,
    maxiter=4,
    econv=1.0e-4,
    dconv=None,
    occ_thresh=None,
    use_hcb=False,
    *args,
    **kwargs,
):
    if world.dimensions != 3:
        raise ValueError(
            f"MadWorld dimensions need to be 3. MadWorld is initialized with {world.dimensions} dims."
        )

    many_body_method = many_body_method.lower()
    if hasattr(orbitals, "lower"):
        orbitals = orbitals.lower()

    if use_hcb and many_body_method not in {"spa", "fci", "cisd", "ccsd"}:
        raise ValueError(
            f"use_hcb=True is only supported with many_body_method in ['spa', 'fci', 'cisd', 'ccsd']; got {many_body_method}."
        )

    molgeom = None
    if Vnuc is None and geometry is None:
        raise Exception("Please provide either a potential or a molecular geometry.")
    elif Vnuc is not None:
        c = nuclear_repulsion
        if n_electrons is None:
            raise Exception(
                "If you provide a potential, you need to specifiy the number of electrons (n_electrons)."
            )
        if n_orbitals is None:
            n_orbitals = n_electrons  # as of right now there is no frozen core implemented for calculations with a custom potential
    else:
        molgeom = MolecularGeometry(geometry)
        c = molgeom.get_nuclear_repulsion()
        Vnuc = molgeom.get_vnuc(world)
        if n_orbitals is None:
            n_orbitals = molgeom.n_core_electrons // 2 + (
                molgeom.n_electrons - molgeom.n_core_electrons
            )

    if orbitals is None or "pno" in orbitals:
        if geometry is None:
            raise Exception(
                "If you want to use PNOs, you need to provide a molecular geometry."
            )
        madpno = MadPNO(world, geometry, n_orbitals=n_orbitals)
        if (many_body_method == "spa" or use_hcb) and "edges" not in kwargs:
            kwargs["edges"] = madpno.get_spa_edges()
        orbitals = madpno.get_orbitals()
        del madpno
    elif "sto" in orbitals and "3g" in orbitals:
        if (many_body_method == "spa" or use_hcb) and "edges" not in kwargs:
            raise Exception(
                "If you want to use the sto-3g basis with many_body_method='spa' or use_hcb=True you need to provide edges."
            )
        if geometry is None:
            raise Exception(
                "If you want to use the sto-3g basis, you need to provide a molecular geometry."
            )
        minbas = AtomicBasisProjector(world, geometry, aobasis="sto-3g")
        orbitals = minbas.orbitals
        # test if we have frozen core: if yes, we need the HF orbitals as core orbitals
        if molgeom.n_core_electrons > 0:
            hf = minbas.solve_scf()
            core = [hf[k] for k in range(molgeom.n_core_electrons // 2)]
            integrals = Integrals(world)
            orbitals = integrals.orthonormalize(orbitals, method="symmetric")
            orbitals = integrals.project_out(kernel=core, target=orbitals)
            orbitals = integrals.normalize(orbitals)
            # most likely no linear dependencies since core at CBS is different from sto-3g orbitals
            orbitals = integrals.orthonormalize(
                orbitals, method="rr_cholesky", rr_thresh=1.0e-5
            )
            orbitals = core + orbitals
            # just to be save
            orbitals = integrals.normalize(orbitals)
    elif "eigen" in orbitals:
        if Vnuc is None:
            raise Exception(
                "If you want to use the eigensolver you need to provide a potential."
            )
        eigen = Eigensolver(world, Vnuc)
        orbitals = eigen.get_orbitals(
            n_orbitals=n_orbitals, n_guess_orbs=n_orbitals + 5
        )
        del eigen

    current = 0.0
    for iteration in range(maxiter):
        integrals = Integrals(world)
        orbitals = integrals.orthonormalize(orbitals=orbitals)
        V = integrals.compute_potential_integrals(orbitals, V=Vnuc)
        T = integrals.compute_kinetic_integrals(orbitals)
        h1 = T + V
        G = integrals.compute_two_body_integrals(orbitals, ordering="chem")

        if many_body_method == "spa":
            mol = sun.Molecule(
                geometry=geometry,
                one_body_integrals=h1,
                two_body_integrals=G.elems,
                constant_term=c,
            )
            guess = numpy.eye(mol.n_orbitals)
            edges = kwargs.get("edges")
            if kwargs.get("grouping") is None:
                grouping = kwargs.get("edges")
            opt = sun.SPAFP.run_spa(
                mol=mol, edges=edges, grouping=grouping, initial_guess=guess
            )
            _, h1, g2 = opt.molecule.get_integrals(
                ignore_active_space=True, ordering="chem"
            )
            G = g2.elems

            core = orbitals[: molgeom.n_core_electrons // 2]
            active = orbitals[molgeom.n_core_electrons // 2 :]
            active = integrals.transform(active, opt.mo_coeff)
            orbitals = core + active

        if many_body_method in PYSCF_METHODS:
            if geometry is None:
                mol = PySCFInterface(
                    n_electrons=n_electrons,
                    one_body_integrals=h1,
                    two_body_integrals=G,
                    constant_term=c,
                )
            else:
                mol = PySCFInterface(
                    geometry=geometry,
                    one_body_integrals=h1,
                    two_body_integrals=G,
                    constant_term=c,
                )
            rdm1, rdm2, energy = mol.compute_rdms(
                method=many_body_method, return_energy=True, use_hcb=use_hcb
            )
        elif many_body_method in TEQUILA_METHODS:
            if use_hcb:
                angles, energy = sun.SPAFP.spa_solve_graph(opt.molecule, edges)
                rdm1, rdm2 = sun.SPAFP.spa_rdms_bosonic(edges, angles, mol.n_orbitals)
            else:
                if geometry is None:
                    mol = TequilaInterface(
                        n_electrons=n_electrons,
                        one_body_integrals=h1,
                        two_body_integrals=G,
                        constant_term=c,
                    )
                else:
                    mol = TequilaInterface(
                        geometry=geometry,
                        one_body_integrals=h1,
                        two_body_integrals=G,
                        constant_term=c,
                    )
                rdm1, rdm2, energy = mol.compute_rdms(
                    method=many_body_method, *args, **kwargs
                )
        elif many_body_method == "dmrg":
            raise Exception("not here yet")
        elif callable(many_body_method):
            rdm1, rdm2, energy = many_body_method(T, V, G, c, *args, **kwargs)
        else:
            raise Exception(
                f"many_body_method={str(many_body_method)} is neither a string that encodes a supported method nor callable\nsupported methods are: {SUPPORTED_RDM_METHODS}"
            )
        print("iteration {} energy {:+2.5f}".format(iteration, energy))

        if numpy.isclose(
            energy, current, atol=econv, rtol=0.0
        ):  # Formula for this is absolute(energy - current) <= (atol + rtol * absolute(current)), I feel like its more intuitive with rtol=0.0 but we can also change it back
            break
        current = energy

        if dconv is None:
            dconv = 10 * econv
        if occ_thresh is None:
            occ_thresh = econv

        degen_tol = 5e-4 if use_hcb else 1e-3
        if molgeom is not None and molgeom.n_core_electrons > 0:
            frozen_core_orbs = orbitals[: molgeom.n_core_electrons // 2]
            active_orbs = orbitals[molgeom.n_core_electrons // 2 :]

            # orbital refinement with frozen core
            opti = OrbitalRefinement(
                world,
                Vnuc,
                c,
                use_hcb,
                orthonormalization_method="mixed",
                degeneracy_tol=degen_tol,
            )
            frozen_core_orbs, active_orbs = opti.get_orbitals(
                orbitals=[frozen_core_orbs, active_orbs],
                rdm1=rdm1,
                rdm2=rdm2,
                opt_thresh=dconv,
                occ_thresh=occ_thresh,
            )
            orbitals = frozen_core_orbs + active_orbs
        else:
            # orbital refinement without frozen core
            opti = OrbitalRefinement(
                world,
                Vnuc,
                c,
                use_hcb,
                orthonormalization_method="mixed",
                degeneracy_tol=degen_tol,
            )
            orbitals = opti.get_orbitals(
                orbitals=orbitals,
                rdm1=rdm1,
                rdm2=rdm2,
                opt_thresh=dconv,
                occ_thresh=occ_thresh,
            )

        del opti

    return energy, orbitals, rdm1, rdm2


PYSCF_METHODS_2D = ["fci"]  # what else can be used in 2d?
TEQUILA_METHODS_2D = []
SUPPORTED_RDM_METHODS_2D = TEQUILA_METHODS_2D + PYSCF_METHODS_2D


def optimize_basis_2D(
    world: MadWorld,
    Vnuc: SavedFct2D,
    n_electrons: int,
    nuclear_repulsion=0.0,
    n_orbitals=None,
    many_body_method="fci",
    orbitals=None,
    maxiter=4,
    econv=1.0e-4,
    dconv=None,
    occ_thresh=None,
    *args,
    **kwargs,
):
    if world.dimensions != 2:
        raise ValueError(
            f"MadWorld dimensions need to be 2. MadWorld is initialized with {world.dimensions} dims."
        )

    many_body_method = many_body_method.lower()
    if hasattr(orbitals, "lower"):
        orbitals = orbitals.lower()

    c = nuclear_repulsion
    if n_orbitals is None:
        n_orbitals = n_electrons  # as of right now there is no frozen core implemented for calculations with a custom potential

    if orbitals is None or "eigen" in orbitals:
        eigen = Eigensolver(world, Vnuc)
        orbitals = eigen.get_orbitals(
            n_orbitals=n_orbitals, n_guess_orbs=n_orbitals + 5
        )
        del eigen

    current = 0.0
    for iteration in range(maxiter):
        integrals = Integrals(world)
        orbitals = integrals.orthonormalize(orbitals=orbitals)
        V = integrals.compute_potential_integrals(orbitals, V=Vnuc)
        T = integrals.compute_kinetic_integrals(orbitals)
        G = integrals.compute_two_body_integrals(orbitals, ordering="chem")
        del integrals

        if many_body_method in PYSCF_METHODS_2D:
            mol = PySCFInterface(
                n_electrons=n_electrons,
                one_body_integrals=T + V,
                two_body_integrals=G,
                constant_term=c,
            )
            rdm1, rdm2, energy = mol.compute_rdms(
                method=many_body_method, return_energy=True
            )
        elif many_body_method in TEQUILA_METHODS_2D:
            mol = TequilaInterface(
                n_electrons=n_electrons,
                one_body_integrals=T + V,
                two_body_integrals=G,
                constant_term=c,
            )
            rdm1, rdm2, energy = mol.compute_rdms(
                method=many_body_method, *args, **kwargs
            )
        elif many_body_method == "dmrg":
            raise Exception("not here yet")
        elif callable(many_body_method):
            rdm1, rdm2, energy = many_body_method(T, V, G, c, *args, **kwargs)
        else:
            raise Exception(
                f"many_body_method={str(many_body_method)} is neither a string that encodes a supported method nor callable\nsupported 2D methods are: {SUPPORTED_RDM_METHODS}"
            )

        print("iteration {} energy {:+2.5f}".format(iteration, energy))

        if numpy.isclose(
            energy, current, atol=econv, rtol=0.0
        ):  # Formula for this is absolute(energy - current) <= (atol + rtol * absolute(current)), I feel like its more intuitive with rtol=0.0 but we can also change it back
            break
        current = energy

        if dconv is None:
            dconv = 10 * econv
        if occ_thresh is None:
            occ_thresh = econv
        opti = OrbitalRefinement(world, Vnuc, c)
        orbitals = opti.get_orbitals(
            orbitals=orbitals,
            rdm1=rdm1,
            rdm2=rdm2,
            opt_thresh=dconv,
            occ_thresh=occ_thresh,
        )
        del opti

    return energy, orbitals, rdm1, rdm2
