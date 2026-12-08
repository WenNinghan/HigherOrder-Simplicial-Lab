"""Rigorous Algebraic, Spectral, Deep Learning & Dynamical Unit Tests."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from simplicial_lab import (
    EdgeLineGraphGCN,
    EdgeMLP,
    HodgeSimplicialNN,
    NodeGCNEdgePredictor,
    SimplicialComplex,
    SimplicialTrajectoryClassifier,
    TiedL1SimplicialNN,
    analytical_bifurcation_curve,
    analytical_mean_field_equilibria,
    cavity_filling_filtration,
    compute_betti_numbers,
    copy_trainable,
    cycle_complex,
    edge_winding_operator,
    generate_homotopy_trajectory_dataset,
    harmonic_basis,
    helmholtz_hodge_decomposition,
    hodge_laplacian_1,
    iacopini_rsc_complex,
    planar_punctured_complex,
    random_simplicial_complex,
    run_hysteresis_sweep,
    simulate_mean_field_ode,
    simulate_stochastic_contagion,
    spectral_completion,
    synthesize_hodge_flow,
    train_and_eval_homotopy_classification,
    train_and_eval_imputation,
    trimolecular_reaction_complex,
)
from simplicial_lab.editorial_style import (
    MM,
    apply_editorial_rc,
    enforce_qa_gates,
    holm_adjust,
    paired_bootstrap_ci,
)


def test_exact_boundary_chain_identity() -> None:
    """Verify partial_1 o partial_2 = 0 (B1 @ B2 == 0) and L1_down @ L1_up == 0 identically."""
    complexes = [
        cycle_complex(n_nodes=7, filled=True),
        planar_punctured_complex(),
        random_simplicial_complex(n_nodes=45, p1=0.22, p2=0.60, seed=7),
        trimolecular_reaction_complex(n_pollutants=6, seed=11),
    ]
    for sc in complexes:
        assert sc.num_triangles > 0
        prod = sc.B1 @ sc.B2
        assert np.all(prod == 0.0), f"Non-zero boundary composition on {sc}: max={np.max(np.abs(prod))}"
        assert sc.verify_boundary_identity() == 0.0

        _, l1_down, l1_up = hodge_laplacian_1(sc, return_components=True)
        assert np.max(np.abs(l1_down @ l1_up)) < 1e-12


def test_exact_betti_numbers_across_topologies() -> None:
    """Verify exact (beta_0, beta_1) on cycles, filled disks, disconnected cycles, and 2-hole mesh."""
    c6_open = cycle_complex(n_nodes=6, filled=False)
    assert compute_betti_numbers(c6_open, method="svd") == (1, 1)
    assert compute_betti_numbers(c6_open, method="spectral") == (1, 1)

    tri_filled = SimplicialComplex(num_nodes=3, triangles=[(0, 1, 2)])
    assert compute_betti_numbers(tri_filled, method="svd") == (1, 0)
    assert compute_betti_numbers(tri_filled, method="spectral") == (1, 0)

    c6_filled = cycle_complex(n_nodes=6, filled=True)
    assert compute_betti_numbers(c6_filled, method="svd") == (1, 0)

    two_cycles = SimplicialComplex(
        num_nodes=6,
        edges=[(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)],
        triangles=[],
    )
    assert compute_betti_numbers(two_cycles, method="svd") == (2, 2)
    assert compute_betti_numbers(two_cycles, method="spectral") == (2, 2)

    punctured = planar_punctured_complex()
    assert compute_betti_numbers(punctured, method="svd") == (1, 2)
    assert compute_betti_numbers(punctured, method="spectral") == (1, 2)


def test_negative_vertex_indices_and_degenerate_simplices_rejected() -> None:
    """Reject negative vertex indices and invalid simplex inputs before building B1/B2."""
    with pytest.raises(ValueError, match="Negative vertex index"):
        SimplicialComplex(num_nodes=3, edges=[(-1, 2)])
    with pytest.raises(ValueError, match="Negative vertex index"):
        SimplicialComplex(num_nodes=3, triangles=[(-1, 0, 2)])
    with pytest.raises(ValueError, match="Self-loop"):
        SimplicialComplex(num_nodes=3, edges=[(1, 1)])
    with pytest.raises(ValueError, match="Degenerate"):
        SimplicialComplex(num_nodes=3, triangles=[(0, 1, 1)])
    with pytest.raises(ValueError, match="non-negative"):
        SimplicialComplex(num_nodes=-2, edges=[(0, 1)])


def test_planar_punctured_complex_validation_and_ear_clipping_caps() -> None:
    """Verify topology validation rejects broken grids and ear-clipping caps have zero flipped triangles."""
    with pytest.raises(ValueError):
        planar_punctured_complex(nx=9, ny=7)
    with pytest.raises(ValueError):
        planar_punctured_complex(nx=11, ny=8)
    with pytest.raises(ValueError):
        planar_punctured_complex(hole_radius=0.50)

    specs = [
        (13, 9, ((-0.44, 0.0), (0.44, 0.0)), 0.25, 42),
        (12, 8, ((-0.44, 0.0), (0.44, 0.0)), 0.21, 1701),
        (16, 11, ((-0.48, 0.08), (0.40, -0.08)), 0.23, 1702),
        (18, 12, ((-0.36, -0.10), (0.52, 0.10)), 0.26, 1703),
        (13, 9, ((0.0, 0.0),), 0.25, 42),
    ]
    for spec in specs:
        sc = planar_punctured_complex(*spec)
        n_holes = len(spec[2])
        assert compute_betti_numbers(sc, method="svd") == (1, n_holes)
        loops = sc.metadata["hole_boundary_loops"]
        assert len(loops) == n_holes
        assert len({frozenset(loop) for loop in loops}) == n_holes

        oriented_caps = sc.metadata["hole_cap_oriented_triangles"]
        assert len(oriented_caps) == n_holes
        for loop, cap in zip(loops, oriented_caps):
            pts = sc.coords[loop]
            poly_area = 0.5 * float(
                np.abs(np.dot(pts[:, 0], np.roll(pts[:, 1], -1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], -1)))
            )
            tri_areas = []
            for u, v, w in cap:
                pu, pv, pw = sc.coords[u], sc.coords[v], sc.coords[w]
                area = 0.5 * float(
                    (pv[0] - pu[0]) * (pw[1] - pu[1]) - (pv[1] - pu[1]) * (pw[0] - pu[0])
                )
                assert area > 0.0, f"Flipped/degenerate cap triangle ({u}, {v}, {w}) with area={area}"
                tri_areas.append(area)
            assert np.isclose(sum(tri_areas), poly_area, rtol=1e-9, atol=1e-12)


def test_cavity_filling_filtration_tracks_n1_history_and_betti() -> None:
    """Verify filtration tracks constant N1 in Phase 1, chord surgery in Phase 2, and beta_1: 142->2->1->0."""
    sc = planar_punctured_complex(seed=42)
    filt = cavity_filling_filtration(sc, num_mesh_steps=10, num_lowest_eigs=8, seed=42)
    assert "n1_history" in filt
    m_end = int(filt["mesh_complete_step"])
    s_lbls = filt["stage_labels"]
    c1_end = int(np.where(s_lbls == "cap_hole_1")[0][-1])
    c2_end = int(np.where(s_lbls == "cap_hole_2")[0][-1])

    assert np.all(filt["n1_history"][: m_end + 1] == sc.num_edges)
    assert filt["n1_history"][c1_end] > sc.num_edges
    assert filt["n1_history"][c2_end] > filt["n1_history"][c1_end]
    assert int(filt["beta_1"][0]) == sc.num_edges - sc.num_nodes + 1
    assert int(filt["beta_1"][m_end]) == 2
    assert int(filt["beta_1"][c1_end]) == 1
    assert int(filt["beta_1"][c2_end]) == 0


def test_harmonic_basis_single_hole_ccw_and_gauge_covariance() -> None:
    """Verify harmonic_basis aligns CCW for beta_1=1 and transforms covariantly under D = diag(+-1)."""
    sc1 = planar_punctured_complex(hole_centers=((0.0, 0.0),), hole_radius=0.25, seed=42)
    assert compute_betti_numbers(sc1) == (1, 1)
    u1 = harmonic_basis(sc1, align_to_holes=True)
    w1 = edge_winding_operator(sc1)
    assert u1.shape == (sc1.num_edges, 1)
    assert float((u1.T @ w1)[0, 0]) > 0.0

    rng = np.random.default_rng(7)
    signs = rng.choice([-1.0, 1.0], size=sc1.num_edges)
    u1_d = harmonic_basis(sc1, align_to_holes=True, edge_orientations=signs)
    assert np.max(np.abs(u1_d - signs[:, None] * u1)) < 1e-12


def test_helmholtz_hodge_orthogonality_and_parseval() -> None:
    """Verify pairwise orthogonality (<1e-10), Parseval energy conservation, and kernel memberships."""
    sc = planar_punctured_complex()
    rng = np.random.default_rng(123)

    flows = [
        rng.standard_normal(sc.num_edges),
        synthesize_hodge_flow(sc, grad_weight=1.4, curl_weight=1.1, harm_weight=0.9, seed=99)["f_total"],
    ]
    for f in flows:
        hhd = helmholtz_hodge_decomposition(sc, f)
        assert np.max(np.abs(hhd.f_total - (hhd.f_grad + hhd.f_curl + hhd.f_harm))) < 1e-12
        assert hhd.orthogonality_errors["grad_curl"] < 1e-10
        assert hhd.orthogonality_errors["grad_harm"] < 1e-10
        assert hhd.orthogonality_errors["curl_harm"] < 1e-10
        assert hhd.parseval_error < 1e-10

        assert np.max(np.abs(sc.B2.T @ hhd.f_grad)) < 1e-10
        assert np.max(np.abs(sc.B1 @ hhd.f_curl)) < 1e-10
        assert np.max(np.abs(sc.B1 @ hhd.f_harm)) < 1e-10
        assert np.max(np.abs(sc.B2.T @ hhd.f_harm)) < 1e-10


def test_contagion_critical_boundaries_and_poisson_stochastic() -> None:
    """Verify exact mean-field critical tolerance, nonlinear instability at (1, l2>1), and Poisson step."""
    eq_crit_sub = analytical_mean_field_equilibria(1.0, 0.8)
    assert eq_crit_sub["stable_zero"] == 0.0
    assert eq_crit_sub["unstable_zero"] is None
    assert eq_crit_sub["stable_endemic"] is None
    assert eq_crit_sub["unstable_separatrix"] is None

    eq_crit_sup = analytical_mean_field_equilibria(1.0, 2.8)
    assert eq_crit_sup["stable_zero"] is None
    assert eq_crit_sup["unstable_zero"] == 0.0
    assert eq_crit_sup["stable_endemic"] is not None and eq_crit_sup["stable_endemic"] > 0.6

    curve_high = analytical_bifurcation_curve(np.linspace(0.0, 1.5, 16), lambda_2=5.0)
    assert float(curve_high["lambda_1_critical_backward"]) == 0.0

    with pytest.raises(ValueError):
        analytical_mean_field_equilibria(-0.1, 2.0)

    _, rho_ode = simulate_mean_field_ode(0.78, 2.8, rho_init=0.40, t_max=60.0, dt=0.05)
    eq_bi = analytical_mean_field_equilibria(0.78, 2.8)
    assert abs(float(rho_ode[-1]) - float(eq_bi["stable_endemic"])) < 1e-6

    sc_rsc = iacopini_rsc_complex(n_nodes=180, mean_k1=18.0, mean_k2=6.0, seed=42)
    with pytest.raises(ValueError):
        simulate_stochastic_contagion(sc_rsc, lambda_1=-0.5, lambda_2=2.8)
    st_lo = simulate_stochastic_contagion(
        sc_rsc, lambda_1=0.78, lambda_2=2.8, rho_init=0.04, t_max=35.0, spontaneous_rate=0.0, seed=8
    )
    st_hi = simulate_stochastic_contagion(
        sc_rsc, lambda_1=0.78, lambda_2=2.8, rho_init=0.32, t_max=35.0, spontaneous_rate=0.0, seed=7
    )
    assert float(st_lo["rho"][-1]) == 0.0
    assert float(st_hi["rho_steady"]) > 0.30


def test_tied_l1_param_count_equivariance_and_rebind() -> None:
    """Verify TiedL1SimplicialNN parameter match, strict local D=diag(+-1) equivariance, and rebind_mesh."""
    sc_src = planar_punctured_complex(seed=42)
    sc_tgt = planar_punctured_complex(nx=12, ny=8, hole_radius=0.21, seed=1701)

    hodge = HodgeSimplicialNN(sc_src, hidden_channels=32, num_layers=4, filter_order=2)
    tied = TiedL1SimplicialNN(sc_src, hidden_channels=40, num_layers=4, filter_order=2)
    assert sum(p.numel() for p in hodge.parameters()) == 25696
    assert sum(p.numel() for p in tied.parameters()) == 27320

    torch.manual_seed(7)
    tied64 = TiedL1SimplicialNN(sc_src, hidden_channels=16, num_layers=3, dtype=torch.float64).eval()
    rng = np.random.default_rng(13)
    signs = rng.choice([-1.0, 1.0], size=sc_src.num_edges)
    d64 = torch.from_numpy(signs).double().view(1, sc_src.num_edges, 1)
    x = torch.randn(3, sc_src.num_edges, 1, dtype=torch.float64)
    m = (torch.rand(3, sc_src.num_edges, 1, dtype=torch.float64) > 0.4).double()
    tied64_d = tied64.with_edge_orientations(sc_src, signs)
    assert not tied64_d.training
    with torch.no_grad():
        err = torch.max(torch.abs(tied64_d(d64 * x, mask=m) - d64 * tied64(x, mask=m))).item()
    assert err < 1e-12

    tied_tgt = tied64.rebind_mesh(sc_tgt)
    assert not tied_tgt.training
    assert tied_tgt.L1_iso_norm.shape == (sc_tgt.num_edges, sc_tgt.num_edges)
    tied64.train()
    assert tied64.rebind_mesh(sc_tgt).training


def test_edge_mlp_zero_floor_and_homotopy_edge_noise() -> None:
    """Verify EdgeMLP outputs identically zero on masked entries and edge_noise_std breaks zero variance."""
    mlp = EdgeMLP(in_channels=1, hidden_channels=16, out_channels=1, equivariant=True).eval()
    with torch.no_grad():
        zeros_out = mlp(torch.zeros(5, 40, 1))
    assert float(torch.max(torch.abs(zeros_out)).item()) == 0.0

    sc = planar_punctured_complex(seed=42)
    lg = EdgeLineGraphGCN(sc, hidden_channels=16, num_layers=2, equivariant=True, dtype=torch.float64).eval()
    x = torch.randn(2, sc.num_edges, 1, dtype=torch.float64)
    with torch.no_grad():
        assert float(torch.max(torch.abs(lg(-x) + lg(x))).item()) < 1e-12

    ds_clean = generate_homotopy_trajectory_dataset(sc, n_per_class=10, edge_noise_std=0.0, seed=42)
    ds_noisy = generate_homotopy_trajectory_dataset(sc, n_per_class=10, edge_noise_std=0.35, seed=42)
    basis = harmonic_basis(sc)
    c_clean = ds_clean["x"].squeeze(-1).numpy() @ basis
    c_noisy = ds_noisy["x"].squeeze(-1).numpy() @ basis
    std_clean = max(c_clean[ds_clean["y"].numpy() == k].std(axis=0).max() for k in range(4))
    std_noisy = max(c_noisy[ds_noisy["y"].numpy() == k].std(axis=0).max() for k in range(4))
    assert std_clean < 1e-5
    assert std_noisy > 0.1


def test_editorial_style_holm_precision_and_qa_gates() -> None:
    """Verify holm_adjust preserves tiny float64 p-values, rejects NaN, and QA gates inspect fig.legends."""
    adj = holm_adjust([1.23e-32, 2.73e-31, 0.01])
    assert adj[0] > 0.0 and np.isclose(adj[0], 3.0 * 1.23e-32, rtol=1e-12)
    assert adj[1] > 0.0 and np.isclose(adj[1], 2.0 * 2.73e-31, rtol=1e-12)
    assert np.isclose(adj[2], 0.01)
    assert holm_adjust([]) == []

    for bad in ([float("nan")], [-0.01], [1.05], [float("inf")]):
        with pytest.raises(ValueError):
            holm_adjust(bad)

    md, lo, hi = paired_bootstrap_ci([0.4, 0.45, 0.5, 0.42, 0.48], n_boot=500, seed=1)
    assert lo <= md <= hi

    apply_editorial_rc()
    fig, ax = plt.subplots(figsize=(190 * MM, 80 * MM), dpi=150)
    ax.plot([0, 1], [0, 1], label="Curve A")
    ax.set_xlabel("X axis")
    ax.set_ylabel("Y axis")
    fig.legend(loc="upper center", frameon=False, fontsize=9.2)
    fig.subplots_adjust(top=0.80, bottom=0.18, left=0.12, right=0.95)
    fig.canvas.draw()
    enforce_qa_gates(fig, min_pt=9.0)
    plt.close(fig)

    fig_bad, ax_bad = plt.subplots(figsize=(190 * MM, 80 * MM), dpi=150)
    ax_bad.plot([0, 1], [0, 1], label="Framed")
    fig_bad.legend(loc="upper center", frameon=True, fontsize=9.2)
    fig_bad.canvas.draw()
    with pytest.raises(AssertionError, match="frameon=True"):
        enforce_qa_gates(fig_bad, min_pt=9.0)
    plt.close(fig_bad)


@pytest.mark.slow
def test_orientation_equivariance_and_solenoidal_expressivity() -> None:
    """Verify model(-x) == -model(x) and HodgeSimplicialNN >> NodeGCN on solenoidal flows."""
    sc = planar_punctured_complex()
    torch.manual_seed(42)
    hodge_net = HodgeSimplicialNN(sc, hidden_channels=24, num_layers=3, equivariant=True, dtype=torch.float64).eval()
    node_net = NodeGCNEdgePredictor(sc, hidden_channels=24, num_layers=3, equivariant=True, dtype=torch.float64).eval()

    x = torch.randn(sc.num_edges, 1, dtype=torch.float64)
    mask = (torch.rand(sc.num_edges, 1, dtype=torch.float64) > 0.4).double()

    with torch.no_grad():
        out_pos = hodge_net(x)
        out_neg = hodge_net(-x)
        assert torch.max(torch.abs(out_neg + out_pos)).item() < 1e-12

        out_m_pos = hodge_net(x, mask=mask)
        out_m_neg = hodge_net(-x, mask=mask)
        assert torch.max(torch.abs(out_m_neg + out_m_pos)).item() < 1e-12

        y_node = node_net(x).squeeze(-1).numpy()
        hhd_node = helmholtz_hodge_decomposition(sc, y_node)
        assert hhd_node.energies["curl"] < 1e-20
        assert hhd_node.energies["harm"] < 1e-20

    metrics = train_and_eval_imputation(
        sc,
        solenoidal_fraction=0.85,
        mask_ratio=0.40,
        n_train=90,
        n_test=36,
        epochs=80,
        hidden_channels=24,
        seed=42,
    )
    r2_hodge = metrics["HodgeSimplicialNN"]["missing_r2"]
    r2_node = metrics["NodeGCN"]["missing_r2"]
    assert r2_hodge > r2_node + 0.35, (
        f"Expected HodgeSimplicialNN ({r2_hodge:.3f}) to strongly outperform NodeGCN ({r2_node:.3f})."
    )


def test_random_local_edge_orientation_gauge_equivariance() -> None:
    """Verify strict equivariance f_{D}(D x) = D f(x) under randomized D = diag(+-1)."""
    sc = planar_punctured_complex()
    rng = np.random.default_rng(2026)
    torch.manual_seed(99)

    hodge_f32 = HodgeSimplicialNN(sc, hidden_channels=24, num_layers=4, equivariant=True, dtype=torch.float32).eval()
    hodge_f64 = HodgeSimplicialNN(sc, hidden_channels=24, num_layers=4, equivariant=True, dtype=torch.float64).eval()
    node_f64 = NodeGCNEdgePredictor(sc, hidden_channels=24, num_layers=4, equivariant=True, dtype=torch.float64).eval()
    clf_f64 = SimplicialTrajectoryClassifier(sc, backbone_type="hodge_snn", hidden_channels=24, dtype=torch.float64).eval()

    x_batch_f64 = torch.randn(4, sc.num_edges, 1, dtype=torch.float64)
    mask_batch_f64 = (torch.rand(4, sc.num_edges, 1, dtype=torch.float64) > 0.35).double()
    x_batch_f32 = x_batch_f64.float()
    mask_batch_f32 = mask_batch_f64.float()

    for _ in range(5):
        signs = rng.choice([-1.0, 1.0], size=sc.num_edges)
        d64 = torch.from_numpy(signs).double().view(1, sc.num_edges, 1)
        d32 = d64.float()

        hodge_f32_d = hodge_f32.with_edge_orientations(sc, signs)
        hodge_f64_d = hodge_f64.with_edge_orientations(sc, signs)
        node_f64_d = node_f64.with_edge_orientations(sc, signs)
        clf_f64_d = clf_f64.with_edge_orientations(sc, signs)

        with torch.no_grad():
            y32 = hodge_f32(x_batch_f32, mask=mask_batch_f32)
            y32_d = hodge_f32_d(d32 * x_batch_f32, mask=mask_batch_f32)
            assert torch.max(torch.abs(y32_d - d32 * y32)).item() < 1e-6

            y64 = hodge_f64(x_batch_f64, mask=mask_batch_f64)
            y64_d = hodge_f64_d(d64 * x_batch_f64, mask=mask_batch_f64)
            assert torch.max(torch.abs(y64_d - d64 * y64)).item() < 1e-12

            yn64 = node_f64(x_batch_f64)
            yn64_d = node_f64_d(d64 * x_batch_f64)
            assert torch.max(torch.abs(yn64_d - d64 * yn64)).item() < 1e-12

            logits = clf_f64(x_batch_f64)
            logits_d = clf_f64_d(d64 * x_batch_f64)
            assert torch.max(torch.abs(logits_d - logits)).item() < 1e-12


@pytest.mark.slow
def test_homotopy_trajectory_classification_advantage() -> None:
    """Verify HodgeSimplicialNN outperforms NodeGCN on cavity homotopy loop classification."""
    sc = planar_punctured_complex()
    acc = train_and_eval_homotopy_classification(
        sc,
        n_train_per_class=45,
        n_test_per_class=30,
        epochs=120,
        hidden_channels=32,
        seed=42,
    )
    assert acc["HodgeSimplicialNN"] > 0.80
    assert acc["HodgeSimplicialNN"] > acc["NodeGCN"] + 0.30
    assert acc["HarmonicCentroid"] == 1.0


@pytest.mark.slow
def test_higher_order_contagion_bistability_and_hysteresis() -> None:
    """Verify discontinuous hysteresis gap > 0.25 at lambda_2=2.8 vs continuous transition at lambda_2=0.8."""
    sweep_bistable = run_hysteresis_sweep(
        lambda_2=2.8,
        lambda_1_grid=np.linspace(0.30, 1.35, 22),
        t_relax=80.0,
        seed=42,
    )
    assert sweep_bistable.max_hysteresis_gap > 0.25, (
        f"Expected bistable hysteresis gap > 0.25, got {sweep_bistable.max_hysteresis_gap:.4f}"
    )

    sweep_continuous = run_hysteresis_sweep(
        lambda_2=0.8,
        lambda_1_grid=np.linspace(0.30, 1.35, 22),
        t_relax=95.0,
        seed=42,
    )
    assert sweep_continuous.max_hysteresis_gap < 0.08


def test_transfer_keeps_unseen_mesh_buffers_and_imputation_observations() -> None:
    source = planar_punctured_complex(seed=42)
    unseen = planar_punctured_complex(nx=12, ny=8, hole_radius=0.21, seed=1701)
    fitted = SimplicialTrajectoryClassifier(source, hidden_channels=4)
    target = SimplicialTrajectoryClassifier(unseen, hidden_channels=4)
    original = target.backbone.L1_down_norm.clone()
    copy_trainable(fitted, target)
    assert source.num_edges != unseen.num_edges
    assert torch.equal(target.backbone.L1_down_norm, original)
    assert torch.equal(target.classifier[0].weight, fitted.classifier[0].weight)
    data = {
        "x_obs": torch.tensor([[[2.0], [0.0], [2.0]]]),
        "mask_obs": torch.tensor([[[1.0], [0.0], [1.0]]]),
    }
    predicted = spectral_completion(data, np.ones((3, 1)))
    np.testing.assert_allclose(predicted, [[2.0, 2.0, 2.0]])


def test_readme_tables_match_results_json() -> None:
    """Programmatically verify README.md key tables & stats stay strictly synced with results/*.json."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    mt = json.loads((root / "results" / "mesh_transfer.json").read_text(encoding="utf-8"))
    an = json.loads((root / "results" / "anisotropic_constitutive_control.json").read_text(encoding="utf-8"))
    bs = json.loads((root / "results" / "benchmark_summary.json").read_text(encoding="utf-8"))

    # Verify Table 2.2 mode counts and source SVD baseline
    k_smooth = mt["protocol"]["low_hodge_mode_count"]
    k_loc = mt["protocol"]["localized_low_hodge_mode_count"]
    svd_src = mt["protocol"]["localized_source_training_svd_mean_r2"]
    assert f"{k_smooth} target low Hodge modes" in readme
    assert f"{k_loc} target low Hodge modes" in readme
    assert f"{svd_src:.4f}" in readme

    # Verify all 12 Table 2.3 means and sample SDs (ddof=1) match JSON exactly
    for reg_key in ("isotropic_imputation_control", "anisotropic_constitutive_operator"):
        for mesh_key in ("source_244", "unseen_shifted_398"):
            block = an[reg_key][mesh_key]
            for model_key in ("hodge_snn", "tied_l1_snn", "unsigned_lg_gcn"):
                arr = np.asarray(block[model_key], dtype=float)
                expected_cell = f"{arr.mean():.4f} ± {arr.std(ddof=1):.3f}"
                assert expected_cell in readme, f"Missing Table 2.3 cell {expected_cell} ({reg_key}/{mesh_key}/{model_key})"

    # Verify paired inference p_holm values are strictly positive (never rounded to 0.0)
    for k, rec in an["mesh_transfer_paired_inference"].items():
        assert rec["p_holm"] > 0.0, f"p_holm truncated to 0.0 for {k}"

    # Verify Section 3 contagion & filtration highlights match benchmark_summary.json
    cont = bs["simplicial_contagion"]
    assert f"{cont['lambda_1_critical_quenched']:.3f}" in readme
    assert f"{cont['max_hysteresis_gap_bistable']:.3f}" in readme
    filt = bs["hodge_spectrum_filtration"]
    assert f"{filt['min_cap_triangle_signed_area']:.4f}" in readme
    assert f"{filt['fully_sealed_spectral_gap']:.4f}" in readme

