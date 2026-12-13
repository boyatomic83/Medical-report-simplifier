import numpy as np
import pytest

from binder_triage import metrics, pdb

TINY_PDB = """ATOM      1  CA  MET A   1       0.000   0.000   0.000  1.00 92.50           C
ATOM      2  CA  ASN A   2       3.800   0.000   0.000  1.00 88.00           C
ATOM      3  CA  ILE A   3       7.600   0.000   0.000  1.00 60.00           C
ATOM      4  CA  THR A   4      11.400   0.000   0.000  1.00 40.00           C
"""


def _rng(seed=0):
    return np.random.default_rng(seed)


def test_kabsch_identity_is_zero():
    P = _rng(0).normal(size=(30, 3))
    assert metrics.kabsch_rmsd(P, P) == pytest.approx(0.0, abs=1e-9)


def test_kabsch_invariant_to_rigid_motion():
    P = _rng(1).normal(size=(30, 3))
    theta = 0.9
    R = np.array([[np.cos(theta), -np.sin(theta), 0],
                  [np.sin(theta), np.cos(theta), 0],
                  [0, 0, 1]])
    Q = P @ R.T + np.array([10.0, -3.0, 2.0])
    assert metrics.kabsch_rmsd(P, Q) == pytest.approx(0.0, abs=1e-9)


def test_kabsch_known_displacement():
    P = _rng(2).normal(size=(100, 3))
    Q = P.copy()
    Q[:, 0] += 0.5  # rigid shift of the whole set -> still zero
    assert metrics.kabsch_rmsd(P, Q) == pytest.approx(0.0, abs=1e-9)
    # iid Gaussian noise of sigma over 3 coords gives RMSD ~ sqrt(3)*sigma
    noisy = P + _rng(3).normal(scale=0.2, size=P.shape)
    assert 0.25 < metrics.kabsch_rmsd(P, noisy) < 0.45


def test_plddt_and_sequence_from_pdb():
    s = pdb.parse_pdb(TINY_PDB)
    assert s.sequence() == "MNIT"
    assert metrics.mean_plddt(s) == pytest.approx((92.5 + 88 + 60 + 40) / 4)
    assert s.ca_coords().shape == (4, 3)


def test_ca_rmsd_between_structures():
    design = pdb.parse_pdb(TINY_PDB)
    assert metrics.ca_rmsd(design, pdb.parse_pdb(TINY_PDB)) == pytest.approx(0.0, abs=1e-6)
    # move a single residue by 0.5 A -> not a rigid motion -> small nonzero RMSD
    refold = pdb.parse_pdb(TINY_PDB.replace("0.000   0.000   0.000",
                                            "0.500   0.000   0.000"))
    assert 0.0 < metrics.ca_rmsd(design, refold) < 0.5


def test_interface_pae_symmetrised_mean():
    pae = np.full((6, 6), 20.0)
    for i in range(3):
        for j in range(3, 6):
            pae[i, j] = pae[j, i] = 5.0
    assert metrics.interface_pae(pae, range(3), range(3, 6)) == pytest.approx(5.0)


def test_developability_flags():
    d = metrics.developability("NIT")        # one N-X-[ST] sequon
    assert d.n_glyc_sequons == 1
    assert metrics.developability("NPT").n_glyc_sequons == 0  # X=P excluded
    hydrophobic = metrics.developability("WLLIVFWLV")
    assert hydrophobic.gravy > 0
    assert hydrophobic.longest_hydrophobic_run >= 8
    charged = metrics.developability("KKKRRR")
    assert charged.net_charge == pytest.approx(6.0)
    assert metrics.developability("CMC").free_cysteines == 2
