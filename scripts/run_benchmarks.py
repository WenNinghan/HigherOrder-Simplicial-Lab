"""Automated Numerical Benchmark Suite for HigherOrder-Simplicial-Lab.

Executes all topological, dynamical, and geometric deep learning benchmarks and writes:
- ``results/benchmark_summary.json``
- ``results/benchmark_table.csv``

Publication-grade 600-DPI figures are generated exclusively by
``scripts/generate_figures.py`` (single source of truth for ``assets/*.png``).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_linear_imputation import evaluate_linear_control
from simplicial_lab import (
    HodgeSimplicialNN,
    analytical_bifurcation_curve,
    analytical_mean_field_equilibria,
    cavity_filling_filtration,
    compute_betti_numbers,
    helmholtz_hodge_decomposition,
    iacopini_rsc_complex,
    planar_punctured_complex,
    run_hysteresis_sweep,
    synthesize_hodge_flow,
    train_and_eval_homotopy_classification,
    train_and_eval_imputation,
    trimolecular_reaction_complex,
)


def run_hhd_diagnostics() -> Dict[str, Any]:
    """Compute exact Helmholtz-Hodge Decomposition diagnostics on the 2-hole reference complex."""
    sc = planar_punctured_complex(seed=42)
    beta_0, beta_1 = compute_betti_numbers(sc, method="svd")
    synth = synthesize_hodge_flow(
        sc, grad_weight=1.15, curl_weight=1.00, harm_weight=1.05, seed=42
    )
    hhd = helmholtz_hodge_decomposition(sc, synth["f_total"])

    div_curl = float(np.max(np.abs(sc.B1 @ hhd.f_curl)))
    curl_grad = float(np.max(np.abs(sc.B2.T @ hhd.f_grad)))
    l1_harm = float(
        np.max(np.abs((sc.B1.T @ (sc.B1 @ hhd.f_harm)) + (sc.B2 @ (sc.B2.T @ hhd.f_harm))))
    )

    return {
        "complex_shape": {"N0": sc.num_nodes, "N1": sc.num_edges, "N2": sc.num_triangles},
        "betti_numbers": {"beta_0": beta_0, "beta_1": beta_1},
        "boundary_identity_error": sc.verify_boundary_identity(),
        "energies": hhd.energies,
        "energy_fractions": hhd.energy_fractions,
        "orthogonality_errors": hhd.orthogonality_errors,
        "parseval_error": hhd.parseval_error,
        "kernel_residuals": {
            "curl_of_grad_linf": curl_grad,
            "div_of_curl_linf": div_curl,
            "l1_of_harm_linf": l1_harm,
        },
    }


def run_contagion_benchmarks() -> Dict[str, Any]:
    """Run Simplicial Contagion Hysteresis & Bistability sweeps and persist sweep arrays."""
    sc_rsc = iacopini_rsc_complex(n_nodes=180, mean_k1=18.0, mean_k2=6.0, seed=42)
    k1_emp, k2_emp = sc_rsc.mean_degrees()

    # Exact quenched pairwise threshold from adjacency spectral radius: <k1> / lambda_max(A)
    adj = np.zeros((sc_rsc.num_nodes, sc_rsc.num_nodes), dtype=np.float64)
    if sc_rsc.num_edges > 0:
        adj[sc_rsc.edges[:, 0], sc_rsc.edges[:, 1]] = 1.0
        adj[sc_rsc.edges[:, 1], sc_rsc.edges[:, 0]] = 1.0
    lmax_adj = float(np.linalg.eigvalsh(adj)[-1]) if sc_rsc.num_nodes > 0 else 1.0
    lambda_1_quenched = float(k1_emp / max(lmax_adj, 1e-12))

    l1_grid = np.linspace(0.20, 1.45, 36)
    sweep_exp = run_hysteresis_sweep(
        sc=sc_rsc, lambda_2=2.8, lambda_1_grid=l1_grid, t_relax=95.0, seed=42
    )
    sweep_cont = run_hysteresis_sweep(
        sc=sc_rsc, lambda_2=0.8, lambda_1_grid=l1_grid, t_relax=95.0, seed=42
    )

    ana_exp = analytical_bifurcation_curve(l1_grid, lambda_2=2.8)
    tip_back = float(ana_exp["lambda_1_critical_backward"])
    eq_bi = analytical_mean_field_equilibria(0.78, 2.8)
    rho_sep = float(eq_bi["unstable_separatrix"] or 0.0)
    rho_end = float(eq_bi["stable_endemic"] or 0.0)

    return {
        "rsc_nodes": sc_rsc.num_nodes,
        "mean_k1": k1_emp,
        "mean_k2": k2_emp,
        "adjacency_spectral_radius": lmax_adj,
        "lambda_1_critical_quenched": lambda_1_quenched,
        "lambda_2_bistable": 2.8,
        "lambda_2_continuous": 0.8,
        "critical_lambda_1_forward": 1.0,
        "critical_lambda_1_backward_analytical": tip_back,
        "max_hysteresis_gap_bistable": sweep_exp.max_hysteresis_gap,
        "bistable_lambda_1_at_max_gap": sweep_exp.bistable_lambda_1_at_max_gap,
        "max_hysteresis_gap_continuous": sweep_cont.max_hysteresis_gap,
        "bistable_separatrix_at_078": rho_sep,
        "bistable_endemic_at_078": rho_end,
        "sweep_grid": {
            "lambda_1": l1_grid.tolist(),
            "rho_forward_bistable": sweep_exp.rho_forward.tolist(),
            "rho_backward_bistable": sweep_exp.rho_backward.tolist(),
            "rho_forward_continuous": sweep_cont.rho_forward.tolist(),
            "rho_backward_continuous": sweep_cont.rho_backward.tolist(),
        },
    }


def run_snn_benchmarks() -> Dict[str, Any]:
    """Run Missing Edge Flux Imputation & Homotopy Trajectory Classification benchmarks."""
    sc = planar_punctured_complex(seed=42)
    eta_grid = [0.0, 0.25, 0.50, 0.75, 1.00]
    model_names = ["NodeGCN", "EdgeMLP", "Isotropic-L1-GCN", "HodgeSimplicialNN"]

    # Check exact global and randomized local D=diag(+-1) orientation equivariance
    torch.manual_seed(42)
    rng_eq = np.random.default_rng(42)
    rand_signs = rng_eq.choice([-1.0, 1.0], size=sc.num_edges)

    net_eq = HodgeSimplicialNN(sc, equivariant=True, dtype=torch.float64).eval()
    net_eq_d = net_eq.with_edge_orientations(sc, rand_signs)
    x_probe = torch.randn(sc.num_edges, 1, dtype=torch.float64)
    m_probe = (torch.rand(sc.num_edges, 1, dtype=torch.float64) > 0.4).double()
    d_col64 = torch.from_numpy(rand_signs).double().unsqueeze(-1)

    net_eq32 = HodgeSimplicialNN(sc, equivariant=True, dtype=torch.float32).eval()
    net_eq32_d = net_eq32.with_edge_orientations(sc, rand_signs)
    x_probe32 = x_probe.float()
    m_probe32 = m_probe.float()
    d_col32 = d_col64.float()

    with torch.no_grad():
        equiv_err = float(torch.max(torch.abs(net_eq(-x_probe) + net_eq(x_probe))).item())
        gauge_err_f64 = float(
            torch.max(
                torch.abs(
                    net_eq_d(d_col64 * x_probe, mask=m_probe)
                    - d_col64 * net_eq(x_probe, mask=m_probe)
                )
            ).item()
        )
        gauge_err_f32 = float(
            torch.max(
                torch.abs(
                    net_eq32_d(d_col32 * x_probe32, mask=m_probe32)
                    - d_col32 * net_eq32(x_probe32, mask=m_probe32)
                )
            ).item()
        )

    imputation_curves: Dict[str, Dict[str, List[float]]] = {
        m: {"r2": [], "mse": [], "overall_r2": [], "overall_mse": []} for m in model_names
    }

    for eta in eta_grid:
        res_eta = train_and_eval_imputation(
            sc,
            solenoidal_fraction=eta,
            mask_ratio=0.40,
            n_train=150,
            n_test=60,
            epochs=130,
            hidden_channels=32,
            lr=3e-3,
            seed=42,
        )
        for m in model_names:
            imputation_curves[m]["r2"].append(res_eta[m]["missing_r2"])
            imputation_curves[m]["mse"].append(res_eta[m]["missing_mse"])
            imputation_curves[m]["overall_r2"].append(res_eta[m]["overall_r2"])
            imputation_curves[m]["overall_mse"].append(res_eta[m]["overall_mse"])

    # Multi-seed homotopy trajectory classification (sample SD with ddof=1)
    seeds = [42, 101, 202]
    classification_models = [*model_names, "HarmonicCentroid"]
    homotopy_runs: Dict[str, List[float]] = {m: [] for m in classification_models}
    for sd in seeds:
        acc_sd = train_and_eval_homotopy_classification(
            sc,
            n_train_per_class=45,
            n_test_per_class=30,
            epochs=120,
            hidden_channels=32,
            lr=3e-3,
            seed=sd,
        )
        for m in classification_models:
            homotopy_runs[m].append(acc_sd[m])

    homotopy_mean = {m: float(np.mean(runs)) for m, runs in homotopy_runs.items()}
    homotopy_std = {
        m: float(np.std(runs, ddof=1)) if len(runs) > 1 else 0.0
        for m, runs in homotopy_runs.items()
    }

    return {
        "orientation_equivariance_max_error_float64": equiv_err,
        "random_gauge_diag_pm1_max_error_float64": gauge_err_f64,
        "random_gauge_diag_pm1_max_error_float32": gauge_err_f32,
        "eta_solenoidal_grid": eta_grid,
        "imputation_by_model": imputation_curves,
        "homotopy_accuracy_mean": homotopy_mean,
        "homotopy_accuracy_std": homotopy_std,
        "homotopy_std_ddof": 1,
        "linear_imputation_control": evaluate_linear_control(),
        "homotopy_seeds": seeds,
        "homotopy_accuracy_by_seed": homotopy_runs,
    }


def run_spectrum_filtration() -> Dict[str, Any]:
    """Compute L1 Hodge Spectrum & Betti-1 cavity-filling filtration diagnostics."""
    sc = planar_punctured_complex(seed=42)
    filt = cavity_filling_filtration(sc, num_mesh_steps=26, num_lowest_eigs=16, seed=42)

    beta_1 = filt["beta_1"]
    gap = filt["spectral_gap"]
    n1_hist = filt["n1_history"]
    mesh_end = int(filt["mesh_complete_step"])
    stage_labels = filt["stage_labels"]

    cap1_indices = np.where(stage_labels == "cap_hole_1")[0]
    cap2_indices = np.where(stage_labels == "cap_hole_2")[0]
    cap1_end = int(cap1_indices[-1]) if len(cap1_indices) > 0 else mesh_end
    cap2_end = int(cap2_indices[-1]) if len(cap2_indices) > 0 else cap1_end

    # Verify non-flipped ear-clipping hole caps have strictly positive signed area
    oriented_caps = sc.metadata.get("hole_cap_oriented_triangles", [])
    cap_areas = []
    for cap in oriented_caps:
        for u, v, w in cap:
            p_u, p_v, p_w = sc.coords[u], sc.coords[v], sc.coords[w]
            area = 0.5 * float(
                (p_v[0] - p_u[0]) * (p_w[1] - p_u[1]) - (p_v[1] - p_u[1]) * (p_w[0] - p_u[0])
            )
            cap_areas.append(area)

    return {
        "initial_1skeleton_beta_1": int(beta_1[0]),
        "punctured_mesh_beta_1": int(beta_1[mesh_end]),
        "after_cavity_a_cap_beta_1": int(beta_1[cap1_end]),
        "after_cavity_b_cap_beta_1": int(beta_1[cap2_end]),
        "n1_phase1_constant": int(n1_hist[mesh_end]),
        "n1_after_cavity_a_cap": int(n1_hist[cap1_end]),
        "n1_after_cavity_b_cap": int(n1_hist[cap2_end]),
        "min_cap_triangle_signed_area": float(min(cap_areas)) if cap_areas else 0.0,
        "punctured_spectral_gap": float(gap[mesh_end]),
        "fully_sealed_spectral_gap": float(gap[cap2_end]),
    }


def write_benchmark_table(results_dir: Path, snn_summary: Dict[str, Any]) -> pd.DataFrame:
    eta_grid = snn_summary["eta_solenoidal_grid"]
    idx_0 = eta_grid.index(0.0)
    idx_50 = eta_grid.index(0.5)
    idx_75 = eta_grid.index(0.75)
    idx_100 = eta_grid.index(1.0)

    rows: List[Dict[str, Any]] = []
    for m in ["NodeGCN", "EdgeMLP", "Isotropic-L1-GCN", "HodgeSimplicialNN"]:
        r2_list = snn_summary["imputation_by_model"][m]["r2"]
        mse_list = snn_summary["imputation_by_model"][m]["mse"]
        ov_r2_list = snn_summary["imputation_by_model"][m]["overall_r2"]
        rows.append(
            {
                "Model": m,
                "Imputation_R2_GradOnly_eta0": round(r2_list[idx_0], 4),
                "Imputation_R2_Balanced_eta50": round(r2_list[idx_50], 4),
                "Imputation_R2_MixedSolenoidal_eta75": round(r2_list[idx_75], 4),
                "Imputation_R2_PureSolenoidal_eta100": round(r2_list[idx_100], 4),
                "Overall_R2_MixedSolenoidal_eta75": round(ov_r2_list[idx_75], 4),
                "Overall_R2_PureSolenoidal_eta100": round(ov_r2_list[idx_100], 4),
                "Imputation_MSE_MixedSolenoidal_eta75": round(mse_list[idx_75], 4),
                "Homotopy_Acc_Mean": round(snn_summary["homotopy_accuracy_mean"][m], 4),
                "Homotopy_Acc_Std": round(snn_summary["homotopy_accuracy_std"][m], 4),
            }
        )

    rows.append(
        {
            "Model": "HarmonicCentroid",
            "Homotopy_Acc_Mean": round(
                snn_summary["homotopy_accuracy_mean"]["HarmonicCentroid"], 4
            ),
            "Homotopy_Acc_Std": round(
                snn_summary["homotopy_accuracy_std"]["HarmonicCentroid"], 4
            ),
        }
    )
    control = snn_summary["linear_imputation_control"]["rows"]
    rows.append(
        {
            "Model": "TrainingFlowSubspace",
            "Imputation_R2_GradOnly_eta0": round(control[idx_0]["missing_r2"], 4),
            "Imputation_R2_Balanced_eta50": round(control[idx_50]["missing_r2"], 4),
            "Imputation_R2_MixedSolenoidal_eta75": round(control[idx_75]["missing_r2"], 4),
            "Imputation_R2_PureSolenoidal_eta100": round(control[idx_100]["missing_r2"], 4),
            "Overall_R2_MixedSolenoidal_eta75": round(control[idx_75]["overall_r2"], 4),
            "Overall_R2_PureSolenoidal_eta100": round(control[idx_100]["overall_r2"], 4),
            "Imputation_MSE_MixedSolenoidal_eta75": round(control[idx_75]["missing_mse"], 4),
        }
    )
    df = pd.DataFrame(rows)
    csv_path = results_dir / "benchmark_table.csv"
    df.to_csv(csv_path, index=False)

    return df


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(1)

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Computing Helmholtz-Hodge Decomposition diagnostics...", flush=True)
    hhd_summary = run_hhd_diagnostics()

    print("[2/4] Running Simplicial Contagion Hysteresis & Bistability sweeps...", flush=True)
    contagion_summary = run_contagion_benchmarks()

    print("[3/4] Training & evaluating HodgeSimplicialNN and baselines...", flush=True)
    snn_summary = run_snn_benchmarks()

    print("[4/4] Computing L1 Hodge Spectrum cavity-filling filtration...", flush=True)
    spectrum_summary = run_spectrum_filtration()

    chem_sc = trimolecular_reaction_complex(n_pollutants=6, seed=42)
    chem_b0, chem_b1 = compute_betti_numbers(chem_sc, method="svd")

    elapsed = time.perf_counter() - t0
    summary = {
        "project": "HigherOrder-Simplicial-Lab",
        "runtime_seconds": round(elapsed, 2),
        "helmholtz_hodge": hhd_summary,
        "simplicial_contagion": contagion_summary,
        "hodge_snn_benchmark": snn_summary,
        "hodge_spectrum_filtration": spectrum_summary,
        "trimolecular_reaction_complex": {
            "N0": chem_sc.num_nodes,
            "N1": chem_sc.num_edges,
            "N2": chem_sc.num_triangles,
            "beta_0": chem_b0,
            "beta_1": chem_b1,
            "boundary_identity_error": chem_sc.verify_boundary_identity(),
        },
    }

    json_path = results_dir / "benchmark_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    df = write_benchmark_table(results_dir, snn_summary)

    print(f"\nAll numerical benchmarks complete in {elapsed:.2f}s!")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
