"""
Using tequila pyscf interface to mitigate maintenance burden
"""

import numpy

HAS_TEQUILA = True
HAS_PYSCF = True
TQ_PYSCF_INTERFACE_WORKING = True
try:
    import tequila as tq

    if "pyscf" not in tq.quantumchemistry.INSTALLED_QCHEMISTRY_BACKENDS:
        try:
            import pyscf
        except ImportError as E:
            HAS_PYSCF = E
        if HAS_PYSCF:
            TQ_PYSCF_INTERFACE_WORKING = False
except ImportError as E:
    HAS_TEQUILA = E
try:
    import pyscf
except ImportError:
    HAS_PYSCF = ImportError

SUPPORTED_RDM_METHODS = [
    "cisd",
    "mp2",
    "ccsd",
    "fci",
    "fci_direct_spin1",
    "fci_direct_spin0",
    "fci_dhf_slow",
    "fci_direct_nosym",
]


class PySCFInterface:
    tqmol = None

    def __init__(
        self,
        one_body_integrals,
        two_body_integrals,
        constant_term,
        n_electrons=None,
        geometry=None,
        *args,
        **kwargs,
    ):
        if not HAS_PYSCF:
            raise ImportError(
                "{}\nPySCFINterface: pyscf not installed; pip install pyscf".format(
                    str(HAS_PYSCF)
                )
            )
        if not HAS_TEQUILA:
            raise ImportError(
                "{}\nTequila not installed; pip install tequila".format(
                    str(HAS_TEQUILA)
                )
            )
        if not TQ_PYSCF_INTERFACE_WORKING:
            raise Exception("tq-pyscf interface broken :-(")

        if not isinstance(two_body_integrals, tq.quantumchemistry.NBodyTensor):
            ordering = None  # will be auto-detected
            if "ordering" in kwargs:
                ordering = kwargs["ordering"]
                kwargs.pop("ordering")
            two_body_integrals = tq.quantumchemistry.NBodyTensor(
                two_body_integrals, ordering=ordering
            )

        two_body_integrals.reorder(to="chem")

        if n_electrons is None and geometry is None:
            raise Exception(
                "Please provide either a number of electrons or a geometry."
            )
        elif geometry is not None:
            mol = tq.Molecule(
                geometry=geometry,
                one_body_integrals=one_body_integrals,
                two_body_integrals=two_body_integrals,
                nuclear_repulsion=constant_term,
                *args,
                **kwargs,
            )
            self.tqmol = tq.quantumchemistry.QuantumChemistryPySCF.from_tequila(
                molecule=mol
            )
            self.n_electrons = self.tqmol.n_electrons
            self.n_orbitals = self.tqmol.n_orbitals
            self.constant_term, self.one_body_integrals, self.two_body_integrals = (
                self.tqmol.get_integrals(ordering="chem")
            )
        else:
            self.n_electrons = (
                n_electrons  # needs to be adapted to allow for frozen core calculations
            )
            self.n_orbitals = one_body_integrals.shape[0]
            self.one_body_integrals = one_body_integrals
            self.two_body_integrals = two_body_integrals
            self.constant_term = constant_term

    def compute_energy(self, method: str, *args, **kwargs):
        if "fci" not in method and self.tqmol is None:
            raise Exception(
                "For cisd, mp2 or ccsd you need to provide a molecular geometry."
            )
        return self.tqmol.compute_energy(method=method, *args, **kwargs)

    def compute_rdms(
        self, method="fci", return_energy=False, use_hcb=False, *args, **kwargs
    ):
        method = method.lower()
        if "fci" in method:
            from pyscf import fci

            c, h1, h2 = (
                self.constant_term,
                self.one_body_integrals,
                self.two_body_integrals,
            )
            if method == "fci":
                if self.n_electrons % 2 == 0:
                    solver = fci.direct_spin0.FCI()
                else:
                    solver = fci.direct_spin1.FCI()
            elif method == "fci_dhf_slow":
                solver = fci.__dict__[method].FCI()
            else:
                nofci_m = method.replace("fci_", "")
                solver = fci.__dict__[nofci_m].FCI()

            if method == "fci_dhf_slow":  # doesn't converge great
                energy, fcivec = solver.kernel(
                    h1,
                    h2.elems,
                    self.n_orbitals,
                    self.n_electrons,
                    nroots=self.n_orbitals,
                )
                if len(fcivec) == self.n_orbitals:
                    fcivec = fcivec[0]
            else:
                energy, fcivec = solver.kernel(
                    h1, h2.elems, self.n_orbitals, self.n_electrons
                )

            energy = energy + c
            if use_hcb:
                rdm1, rdm2 = self.get_rdms_hcb(method="fci", wfn=fcivec)
            else:
                rdm1, rdm2 = solver.make_rdm12(
                    fcivec, self.n_orbitals, self.n_electrons
                )
                rdm2 = numpy.swapaxes(rdm2, 1, 2)
        elif "ci" in method:
            from pyscf import ci

            hf = self.tqmol._get_hf(do_not_solve=True, **kwargs)
            cisd = ci.CISD(hf)
            cisd.kernel()
            energy = cisd.e_tot
            if use_hcb:
                rdm1, rdm2 = self.get_rdms_hcb(method="cisd", wfn=cisd)
            else:
                rdm1 = cisd.make_rdm1()
                rdm2 = cisd.make_rdm2()
                rdm2 = numpy.swapaxes(rdm2, 1, 2)
        elif "cc" in method:
            from pyscf import cc

            hf = self.tqmol._get_hf(do_not_solve=True, **kwargs)
            ccsd = cc.CCSD(hf)
            ccsd.kernel()
            energy = ccsd.e_tot
            if use_hcb:
                rdm1, rdm2 = self.get_rdms_hcb(method="ccsd", wfn=ccsd)
            else:
                rdm1 = ccsd.make_rdm1()
                rdm2 = ccsd.make_rdm2()
                rdm2 = numpy.swapaxes(rdm2, 1, 2)
        elif "mp2" in method:
            from pyscf import mp

            hf = self.tqmol._get_hf(do_not_solve=True, **kwargs)
            mp2 = mp.MP2(hf)
            mp2.kernel()
            energy = mp2.e_tot
            rdm1 = mp2.make_rdm1()
            rdm2 = mp2.make_rdm2()
            rdm2 = numpy.swapaxes(rdm2, 1, 2)
        else:
            raise Exception(
                f"compute_rdms: method={method} not supported (yet)\nsupported are{SUPPORTED_RDM_METHODS}"
            )

        if return_energy:
            return rdm1, rdm2, energy
        return rdm1, rdm2

    def get_rdms_hcb(self, method, wfn):
        def get_rdms_hcb_fci(n_orbitals, n_elec, wfn):
            from pyscf import fci

            # Project the FCI coefficient matrix onto paired alpha=beta configurations
            paired_strs = fci.cistring.make_strings(range(n_orbitals), n_elec // 2)
            coeffs = numpy.zeros(2**n_orbitals)
            coeffs[paired_strs] = numpy.diag(wfn)
            norm = numpy.linalg.norm(coeffs)
            coeffs /= norm

            probabilities = numpy.abs(coeffs) ** 2

            # rdm1[i, j] = <b_i^ b_j>
            rdm1 = numpy.zeros((n_orbitals, n_orbitals))
            for i in range(n_orbitals):
                i_occupied = (paired_strs & (2**i)) != 0
                rdm1[i, i] = probabilities[paired_strs[i_occupied]].sum()
                for j in range(i):
                    j_occupied = (paired_strs & (2**j)) != 0
                    j_to_i_allowed = j_occupied & ~i_occupied
                    initial_strs = paired_strs[j_to_i_allowed]
                    final_strs = initial_strs ^ (2**i) ^ (2**j)
                    rdm1[i, j] = numpy.vdot(coeffs[final_strs], coeffs[initial_strs])
                    rdm1[j, i] = rdm1[i, j]

            # rdm2[i, j] = <n_i n_j>; diagonal is <n_i> because HCB occupations are 0 or 1.
            rdm2 = numpy.zeros((n_orbitals, n_orbitals))
            for i in range(n_orbitals):
                rdm2[i, i] = rdm1[i, i]
                occupied_i = ((paired_strs >> i) & 1) != 0
                for j in range(i):
                    occupied_j = ((paired_strs >> j) & 1) != 0
                    rdm2[i, j] = probabilities[
                        paired_strs[occupied_i & occupied_j]
                    ].sum()
                    rdm2[j, i] = rdm2[i, j]

            return rdm1, rdm2

        def hcb_rdms_sparse(strs, coeffs, norb):
            c = coeffs / numpy.linalg.norm(coeffs)

            # occ[s, p] is True when configuration s has orbital p occupied.
            occ = ((strs[:, None] >> numpy.arange(norb)) & 1).astype(bool)

            # rdm2[p, q] = <n_p n_q>
            probabilities = numpy.abs(c) ** 2
            weighted_occ = probabilities[:, None] * occ
            rdm2 = occ.T.astype(float) @ weighted_occ

            # rdm1[p, p] = <n_p>
            rdm1 = numpy.diag(numpy.diag(rdm2)).copy()

            for p in range(norb):
                for q in range(p):
                    # q -> p allowed when q is occupied and p is empty.
                    q_to_p_allowed = occ[:, q] & ~occ[:, p]
                    initial_strs = strs[q_to_p_allowed]
                    initial_coeffs = c[q_to_p_allowed]
                    if not len(initial_strs):
                        continue

                    # Flip bits q and p to form the pair-moved configurations.
                    final_strs = initial_strs ^ (1 << p) ^ (1 << q)
                    final_positions = numpy.searchsorted(strs, final_strs)
                    found = final_positions < len(strs)
                    found[found] &= strs[final_positions[found]] == final_strs[found]

                    # Missing targets are absent from this sparse/truncated state.
                    value = numpy.dot(c[final_positions[found]], initial_coeffs[found])
                    rdm1[p, q] = value
                    rdm1[q, p] = value

            return rdm1, rdm2

        def get_rdms_hcb_cisd(cisd):
            """HCB RDMs of the seniority-zero projection of a PySCF RCISD wavefunction.
            Projected state: c0|HF> + sum_ia c2[i,i,a,a] |pair i -> a>."""
            c0, c1, c2 = cisd.cisdvec_to_amplitudes(cisd.ci)
            nocc, nvir = c1.shape
            hf = (1 << nocc) - 1
            strs, coeffs = [hf], [c0]
            for i in range(nocc):
                for a in range(nvir):
                    strs.append(hf ^ (1 << i) | (1 << (nocc + a)))  # pair i -> a
                    coeffs.append(c2[i, i, a, a])
            strs = numpy.array(strs, dtype=numpy.int64)
            coeffs = numpy.array(coeffs)
            order = numpy.argsort(strs)
            return hcb_rdms_sparse(strs[order], coeffs[order], nocc + nvir)

        import itertools

        import numpy

        def _perms_with_sign(m):
            out = []
            for p in itertools.permutations(range(m)):
                inv = sum(p[i] > p[j] for i in range(m) for j in range(i + 1, m))
                out.append((numpy.array(p, dtype=numpy.intp), (-1) ** inv))
            return out

        def _partial_matchings(n):
            """All ways to split range(n) into unordered pairs + singletons."""

            def rec(rem):
                if not rem:
                    yield (), ()
                    return
                f, rest = rem[0], rem[1:]
                for pr, sg in rec(rest):
                    yield pr, (f,) + sg
                for k, g in enumerate(rest):
                    for pr, sg in rec(rest[:k] + rest[k + 1 :]):
                        yield ((f, g),) + pr, sg

            return list(rec(tuple(range(n))))

        def paired_ccsd_coeffs(t1, t2, max_pair_exc=None, chunk=200_000):
            """<D_pair| exp(T1+T2) |HF> for all seniority-zero determinants with
            <= max_pair_exc pair excitations, vectorised over determinants.

            Uses the spin-free form T = sum t1[i,a] E_ai + 1/2 sum t2[i,j,a,b] E_ai E_bj.
            For a pair excitation O -> V (|O|=|V|=m) the coefficient is
                sum_{pi_a, pi_b in S_m} sgn(pi_a) sgn(pi_b) lhaf(W(pi_a, pi_b))
            where the 2m 'arrows' are (i_alpha -> pi_a(i)) and (i_beta -> pi_b(i)),
            W[r,r] = t1[h_r, p_r] and W[r,s] = t2[h_r, h_s, p_r, p_s].
            lhaf = loop hafnian (sum over partial matchings).
            """
            nocc, nvir = t1.shape
            if max_pair_exc is None:
                max_pair_exc = min(nocc, nvir)
            max_pair_exc = min(max_pair_exc, nocc, nvir)
            hf = (1 << nocc) - 1

            all_strs = [numpy.array([hf], dtype=numpy.int64)]
            all_coeffs = [numpy.ones(1)]
            for m in range(1, max_pair_exc + 1):
                Io = numpy.array(
                    list(itertools.combinations(range(nocc), m)), dtype=numpy.intp
                )
                Av = numpy.array(
                    list(itertools.combinations(range(nvir), m)), dtype=numpy.intp
                )
                perms = _perms_with_sign(m)
                matchings = _partial_matchings(2 * m)
                pairs_rs = [(r, s) for r in range(2 * m) for s in range(r + 1, 2 * m)]

                hole_bits = (numpy.int64(1) << Io.astype(numpy.int64)).sum(1)
                part_bits = (numpy.int64(1) << (Av + nocc).astype(numpy.int64)).sum(1)

                n_tot = len(Io) * len(Av)
                for start in range(0, n_tot, chunk):
                    idx = numpy.arange(start, min(start + chunk, n_tot))
                    iI, iA = numpy.divmod(idx, len(Av))
                    h, p = Io[iI], Av[iA]  # (n, m) each
                    H = numpy.concatenate(
                        [h, h], axis=1
                    )  # alpha arrows, then beta arrows
                    c = numpy.zeros(len(idx))
                    for pa, sa in perms:
                        for pb, sb in perms:
                            P = numpy.concatenate([p[:, pa], p[:, pb]], axis=1)
                            g1 = [t1[H[:, r], P[:, r]] for r in range(2 * m)]
                            g2 = {
                                (r, s): t2[H[:, r], H[:, s], P[:, r], P[:, s]]
                                for r, s in pairs_rs
                            }
                            acc = numpy.zeros(len(idx))
                            for prs, sgl in matchings:
                                term = numpy.ones(len(idx))
                                for r in sgl:
                                    term *= g1[r]
                                for rs in prs:
                                    term *= g2[rs]
                                acc += term
                            c += (sa * sb) * acc
                    all_strs.append((hf ^ hole_bits[iI]) | part_bits[iA])
                    all_coeffs.append(c)

            strs = numpy.concatenate(all_strs)
            coeffs = numpy.concatenate(all_coeffs)
            o = numpy.argsort(strs)
            return strs[o], coeffs[o]

        def get_rdms_hcb_ccsd(mycc, max_pair_exc=3):
            """HCB RDMs of the seniority-zero projection of a converged RCCSD ket (MO basis of the CCSD)."""
            norb = sum(mycc.t1.shape)
            strs, coeffs = paired_ccsd_coeffs(mycc.t1, mycc.t2, max_pair_exc)
            return hcb_rdms_sparse(strs, coeffs, norb)

        if method == "fci":
            return get_rdms_hcb_fci(self.n_orbitals, self.n_electrons, wfn)
        elif method == "cisd":
            return get_rdms_hcb_cisd(wfn)
        elif method == "ccsd":
            return get_rdms_hcb_ccsd(wfn)
