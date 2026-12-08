"""Matched-architecture Signed Tied-L1 control vs. Decoupled HodgeSimplicialNN.

Addresses two methodological confounds in standard simplicial benchmarks:
1. EdgeLineGraphGCN mixes 75% unsigned line-graph adjacency with 25% L1 and lacks
   mask-observation gating, harmonic readout, and observed-edge skip connections.
   Here we evaluate the parameter-matched, orientation-equivariant TiedL1SimplicialNN
   (27,320 vs. 25,696 parameters) imported from ``simplicial_lab.models`` that shares
   every architectural component of HodgeSimplicialNN except replacing separate
   (L1_down^k, L1_up^k) filter weights with tied L1^k = (L1_down + L1_up)^k.
2. Evaluates 10 paired random seeds across source (244 edges) and unseen target
   meshes (398 edges) under:
   - Regime A (Isotropic imputation control): equal gradient/curl scaling with
     scale-invariant std-normalized harmonic circulation (~11% harmonic energy);
   - Regime B (Anisotropic divergence/curl constitutive operator): opposing irrotational
     vs. solenoidal transport (+1.15 f_grad - 0.95 f_curl + 0.65 f_harm, ~16% harmonic)
     where L1_down and L1_up share overlapping positive spectra so any polynomial p(L1)
     conflates gradient and curl modes;
   plus consistent 3-seed paired inference (paired Wilcoxon + per-seed exact McNemar)
   on the cross-mesh transfer results.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest, wilcoxon
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simplicial_lab.complexes import SimplicialComplex, planar_punctured_complex
from simplicial_lab.editorial_style import holm_adjust, paired_bootstrap_ci
from simplicial_lab.hodge import harmonic_basis, helmholtz_hodge_decomposition
from simplicial_lab.models import (
    EdgeLineGraphGCN,
    HodgeSimplicialNN,
    TiedL1ConvLayer,  # noqa: F401 - re-exported for backward compatibility
    TiedL1SimplicialNN,
    copy_trainable,
)


def _param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _generate_constitutive_dataset(
    mesh: SimplicialComplex,
    n_samples: int,
    seed: int,
    anisotropic: bool,
    mask_ratio: float = 0.40,
    patch_sigma: float = 0.16,
    noise_std: float = 0.03,
) -> Dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    B1 = mesh.B1.astype(float)
    B2 = mesh.B2.astype(float)
    U_h = harmonic_basis(mesh)
    v_xy = mesh.coords
    t_xy = v_xy[mesh.triangles].mean(axis=1)
    n_e = mesh.num_edges

    xs, ys, ms = [], [], []
    for _ in range(n_samples):
        psi = np.zeros(len(t_xy), dtype=float)
        for _ in range(4):
            c = t_xy[rng.integers(len(t_xy))]
            psi += rng.normal(0.0, 1.0) * np.exp(
                -np.sum((t_xy - c) ** 2, axis=1) / (2.0 * patch_sigma**2)
            )
        phi = np.zeros(len(v_xy), dtype=float)
        for _ in range(4):
            c = v_xy[rng.integers(len(v_xy))]
            phi += rng.normal(0.0, 1.0) * np.exp(
                -np.sum((v_xy - c) ** 2, axis=1) / (2.0 * patch_sigma**2)
            )

        f_curl = B2 @ psi
        f_grad = B1.T @ phi
        f_curl = f_curl / (np.std(f_curl) + 1e-8)
        f_grad = f_grad / (np.std(f_grad) + 1e-8)
        if U_h.shape[1] > 0:
            f_harm = U_h @ rng.normal(0.0, 1.0, size=U_h.shape[1])
            std_h = np.std(f_harm)
            f_harm = (f_harm / (std_h + 1e-8)) if std_h > 1e-12 else np.zeros_like(f_curl)
        else:
            f_harm = np.zeros_like(f_curl)

        f_in = f_grad + f_curl + 0.5 * f_harm
        scale_in = np.std(f_in) + 1e-8
        f_in_norm = f_in / scale_in

        if not anisotropic:
            y = np.tanh(1.25 * f_in_norm) + 0.45 * f_in_norm
            y = y / (np.std(y) + 1e-8)
            x_clean = y
        else:
            raw_aniso = (1.15 * f_grad - 0.95 * f_curl + 0.65 * f_harm) / scale_in
            y = np.tanh(1.25 * raw_aniso) + 0.45 * raw_aniso
            y = y / (np.std(y) + 1e-8)
            x_clean = f_in_norm

        m = np.ones(n_e, dtype=np.float32)
        m[rng.choice(n_e, size=int(round(mask_ratio * n_e)), replace=False)] = 0.0
        x_noisy = (x_clean + rng.normal(0.0, noise_std, size=n_e)) * m
        xs.append(x_noisy.astype(np.float32))
        ys.append(y.astype(np.float32))
        ms.append(m)

    return {
        "x_obs": torch.tensor(np.array(xs))[..., None],
        "y_true": torch.tensor(np.array(ys))[..., None],
        "mask_obs": torch.tensor(np.array(ms))[..., None],
    }


def _mean_hhd_energy_fractions(mesh: SimplicialComplex, y_tensor: torch.Tensor) -> Dict[str, float]:
    ys = y_tensor.squeeze(-1).detach().cpu().numpy()
    fracs = [helmholtz_hodge_decomposition(mesh, y).energy_fractions for y in ys]
    return {k: float(np.mean([f[k] for f in fracs])) for k in ("grad", "curl", "harm")}


def _r2_missing(
    pred: torch.Tensor,
    y_true: torch.Tensor,
    mask_obs: torch.Tensor,
    all_edges: bool,
) -> float:
    if all_edges:
        err = (pred - y_true).reshape(-1).detach().numpy()
        yt = y_true.reshape(-1).detach().numpy()
    else:
        miss = (1.0 - mask_obs) > 0.5
        err = (pred[miss] - y_true[miss]).detach().numpy()
        yt = y_true[miss].detach().numpy()
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _seed_worker(args: Tuple[bool, int, int]) -> Dict[str, Any]:
    torch.set_num_threads(1)
    anisotropic, seed, epochs = args
    sc_src = planar_punctured_complex(
        13, 9, hole_centers=((-0.44, 0.0), (0.44, 0.0)), hole_radius=0.25, seed=42
    )
    sc_tgt = planar_punctured_complex(
        16, 11, hole_centers=((-0.48, 0.08), (0.40, -0.08)), hole_radius=0.23, seed=1702
    )
    residual_input = not anisotropic
    all_edges = anisotropic

    tr = _generate_constitutive_dataset(
        sc_src, n_samples=150, seed=seed * 13 + 1, anisotropic=anisotropic
    )
    te_src = _generate_constitutive_dataset(
        sc_src, n_samples=64, seed=seed * 13 + 2, anisotropic=anisotropic
    )
    te_tgt = _generate_constitutive_dataset(
        sc_tgt, n_samples=64, seed=seed * 13 + 3, anisotropic=anisotropic
    )

    torch.manual_seed(seed)
    m_hodge = HodgeSimplicialNN(sc_src, hidden_channels=32, num_layers=4, filter_order=2)
    torch.manual_seed(seed)
    m_tied = TiedL1SimplicialNN(sc_src, hidden_channels=40, num_layers=4, filter_order=2)
    torch.manual_seed(seed)
    m_ulg = EdgeLineGraphGCN(sc_src, hidden_channels=48, num_layers=4)

    res: Dict[str, Any] = {"seed": seed, "anisotropic": anisotropic}
    for name, net in (
        ("hodge_snn", m_hodge),
        ("tied_l1_snn", m_tied),
        ("unsigned_lg_gcn", m_ulg),
    ):
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        net.train()
        for _ in range(epochs):
            opt.zero_grad()
            if name in ("hodge_snn", "tied_l1_snn"):
                pred = net(tr["x_obs"], mask=tr["mask_obs"], residual_input=residual_input)
            else:
                pred = net(tr["x_obs"], mask=tr["mask_obs"])
            if all_edges:
                loss = torch.mean((pred - tr["y_true"]) ** 2)
            else:
                w = 1.0 + 2.0 * (1.0 - tr["mask_obs"])
                loss = torch.mean(w * (pred - tr["y_true"]) ** 2)
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            if name == "hodge_snn":
                p_s = net(te_src["x_obs"], mask=te_src["mask_obs"], residual_input=residual_input)
                net_t = net.with_edge_orientations(sc_tgt, np.ones(sc_tgt.num_edges))
                p_t = net_t(te_tgt["x_obs"], mask=te_tgt["mask_obs"], residual_input=residual_input)
            elif name == "tied_l1_snn":
                p_s = net(te_src["x_obs"], mask=te_src["mask_obs"], residual_input=residual_input)
                net_t = net.rebind_mesh(sc_tgt)
                p_t = net_t(te_tgt["x_obs"], mask=te_tgt["mask_obs"], residual_input=residual_input)
            else:
                p_s = net(te_src["x_obs"], mask=te_src["mask_obs"])
                net_t = copy_trainable(
                    net, EdgeLineGraphGCN(sc_tgt, hidden_channels=48, num_layers=4)
                )
                p_t = net_t(te_tgt["x_obs"], mask=te_tgt["mask_obs"])

            res[f"{name}_src"] = _r2_missing(p_s, te_src["y_true"], te_src["mask_obs"], all_edges=all_edges)
            res[f"{name}_tgt"] = _r2_missing(p_t, te_tgt["y_true"], te_tgt["mask_obs"], all_edges=all_edges)
    return res


def _paired_stats(a: List[float], b: List[float], label: str) -> Dict[str, Any]:
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    diff = arr_a - arr_b
    md, lo, hi = paired_bootstrap_ci(diff, n_boot=10000, seed=2026)
    p_raw = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff, alternative="two-sided").pvalue)
    return {
        "contrast": label,
        "mean_a": float(arr_a.mean()),
        "sd_a": float(arr_a.std(ddof=1)),
        "mean_b": float(arr_b.mean()),
        "sd_b": float(arr_b.std(ddof=1)),
        "mean_diff": md,
        "ci95": [lo, hi],
        "p_raw": p_raw,
    }


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(1)

    sc_src = planar_punctured_complex(
        13, 9, hole_centers=((-0.44, 0.0), (0.44, 0.0)), hole_radius=0.25, seed=42
    )
    sc_tgt = planar_punctured_complex(
        16, 11, hole_centers=((-0.48, 0.08), (0.40, -0.08)), hole_radius=0.23, seed=1702
    )
    seeds = [101 + 17 * k for k in range(10)]
    jobs = [(False, s, 140) for s in seeds] + [(True, s, 140) for s in seeds]

    # Measure scale-invariant HHD target energy fractions for transparency
    hhd_diagnostics = {
        "isotropic_source_244": _mean_hhd_energy_fractions(
            sc_src, _generate_constitutive_dataset(sc_src, 64, seed=9001, anisotropic=False)["y_true"]
        ),
        "isotropic_unseen_398": _mean_hhd_energy_fractions(
            sc_tgt, _generate_constitutive_dataset(sc_tgt, 64, seed=9002, anisotropic=False)["y_true"]
        ),
        "anisotropic_source_244": _mean_hhd_energy_fractions(
            sc_src, _generate_constitutive_dataset(sc_src, 64, seed=9003, anisotropic=True)["y_true"]
        ),
        "anisotropic_unseen_398": _mean_hhd_energy_fractions(
            sc_tgt, _generate_constitutive_dataset(sc_tgt, 64, seed=9004, anisotropic=True)["y_true"]
        ),
    }

    print(f"[Simplicial Control] Running {len(jobs)} paired jobs sequentially...", flush=True)
    rows = []
    for idx_j, jb in enumerate(jobs, 1):
        r = _seed_worker(jb)
        rows.append(r)
        if idx_j % 5 == 0:
            print(f"  completed {idx_j}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    def _pack(aniso_flag: bool) -> Dict[str, Any]:
        sub = sorted([r for r in rows if r["anisotropic"] == aniso_flag], key=lambda r: r["seed"])
        return {
            "params": {
                "HodgeSimplicialNN_h32": _param_count(HodgeSimplicialNN(sc_src, hidden_channels=32)),
                "TiedL1SimplicialNN_h40": _param_count(TiedL1SimplicialNN(sc_src, hidden_channels=40)),
                "UnsignedLG_EdgeGCN_h48": _param_count(EdgeLineGraphGCN(sc_src, hidden_channels=48)),
            },
            "source_244": {
                "hodge_snn": [r["hodge_snn_src"] for r in sub],
                "tied_l1_snn": [r["tied_l1_snn_src"] for r in sub],
                "unsigned_lg_gcn": [r["unsigned_lg_gcn_src"] for r in sub],
            },
            "unseen_shifted_398": {
                "hodge_snn": [r["hodge_snn_tgt"] for r in sub],
                "tied_l1_snn": [r["tied_l1_snn_tgt"] for r in sub],
                "unsigned_lg_gcn": [r["unsigned_lg_gcn_tgt"] for r in sub],
            },
        }

    iso = _pack(False)
    aniso = _pack(True)

    contrasts = [
        _paired_stats(
            iso["source_244"]["hodge_snn"],
            iso["source_244"]["tied_l1_snn"],
            "Isotropic Source (244): HodgeSNN - TiedL1SNN",
        ),
        _paired_stats(
            iso["unseen_shifted_398"]["hodge_snn"],
            iso["unseen_shifted_398"]["tied_l1_snn"],
            "Isotropic Unseen (398): HodgeSNN - TiedL1SNN",
        ),
        _paired_stats(
            iso["unseen_shifted_398"]["tied_l1_snn"],
            iso["unseen_shifted_398"]["unsigned_lg_gcn"],
            "Isotropic Unseen (398): TiedL1SNN - UnsignedLG",
        ),
        _paired_stats(
            aniso["source_244"]["hodge_snn"],
            aniso["source_244"]["tied_l1_snn"],
            "Anisotropic Source (244): HodgeSNN - TiedL1SNN",
        ),
        _paired_stats(
            aniso["unseen_shifted_398"]["hodge_snn"],
            aniso["unseen_shifted_398"]["tied_l1_snn"],
            "Anisotropic Unseen (398): HodgeSNN - TiedL1SNN",
        ),
        _paired_stats(
            aniso["unseen_shifted_398"]["hodge_snn"],
            aniso["unseen_shifted_398"]["unsigned_lg_gcn"],
            "Anisotropic Unseen (398): HodgeSNN - UnsignedLG",
        ),
    ]
    for c, pa in zip(contrasts, holm_adjust([x["p_raw"] for x in contrasts])):
        c["p_holm"] = pa

    # Consistent 3-seed paired inference on mesh_transfer.json (plus per-seed exact McNemar)
    mt_path = ROOT / "results" / "mesh_transfer.json"
    mt_inference: Dict[str, Any] = {}
    if mt_path.exists():
        mt = json.loads(mt_path.read_text(encoding="utf-8"))
        heldout_meshes = ("coarse", "shifted", "fine")
        seed_keys = tuple(str(s) for s in mt["protocol"]["training_seeds"])
        harm_hits: List[float] = []
        hodge_prob_hits: List[float] = []
        per_seed_hits: Dict[str, List[bool]] = {s: [] for s in seed_keys}
        vortex_sse_hodge: List[float] = []
        vortex_sse_iso: List[float] = []
        vortex_sse_low: List[float] = []

        for m_name in heldout_meshes:
            m_rec = mt["meshes"][m_name]
            y_true = np.asarray(m_rec["class_labels"], dtype=int)
            harm_pred = np.asarray(
                m_rec["loop_predictions_by_seed"][seed_keys[0]]["harmonic_centroid"], dtype=int
            )
            harm_hits.extend((harm_pred == y_true).astype(float).tolist())
            seed_hit_rows = []
            for s in seed_keys:
                hits_s = np.asarray(m_rec["loop_predictions_by_seed"][s]["hodge_snn"], dtype=int) == y_true
                per_seed_hits[s].extend(hits_s.tolist())
                seed_hit_rows.append(hits_s.astype(float))
            hodge_prob_hits.extend(np.mean(seed_hit_rows, axis=0).tolist())

            miss_cnt = float(m_rec["localized_flux_linear"]["low_hodge"]["missing_count"]) / 60.0
            vortex_sse_hodge.extend(
                (
                    np.mean(
                        [
                            m_rec["localized_flux_neural_by_seed"][s]["hodge_snn"]["sse_by_signal"]
                            for s in seed_keys
                        ],
                        axis=0,
                    )
                    / miss_cnt
                ).tolist()
            )
            vortex_sse_iso.extend(
                (
                    np.mean(
                        [
                            m_rec["localized_flux_neural_by_seed"][s]["isotropic_l1"]["sse_by_signal"]
                            for s in seed_keys
                        ],
                        axis=0,
                    )
                    / miss_cnt
                ).tolist()
            )
            vortex_sse_low.extend(
                (
                    np.asarray(m_rec["localized_flux_linear"]["low_hodge"]["sse_by_signal"], dtype=float)
                    / miss_cnt
                ).tolist()
            )

        harm_arr = np.asarray(harm_hits, dtype=float)
        hodge_arr = np.asarray(hodge_prob_hits, dtype=float)
        loop_diff = harm_arr - hodge_arr
        loop_md, loop_lo, loop_hi = paired_bootstrap_ci(100.0 * loop_diff, n_boot=10000, seed=2026)
        p_wilcoxon_3seed = (
            1.0
            if np.allclose(loop_diff, 0.0)
            else float(wilcoxon(loop_diff, alternative="two-sided").pvalue)
        )

        # Report per-seed exact McNemar binomial tests across ALL 3 training seeds
        per_seed_mcnemar: Dict[str, Dict[str, Any]] = {}
        per_seed_p_raw = []
        for s in seed_keys:
            sh = np.asarray(per_seed_hits[s], dtype=bool)
            n_ho = int(np.sum((harm_arr == 1.0) & (~sh)))
            n_hd = int(np.sum((harm_arr == 0.0) & sh))
            p_mc = (
                float(binomtest(n_ho, n_ho + n_hd, 0.5).pvalue)
                if (n_ho + n_hd) > 0
                else 1.0
            )
            per_seed_p_raw.append(p_mc)
            per_seed_mcnemar[s] = {
                "hodge_acc_pct": float(100.0 * sh.mean()),
                "discordant_harm_only": n_ho,
                "discordant_hodge_only": n_hd,
                "p_mcnemar": p_mc,
            }
        for s, p_mc_adj in zip(seed_keys, holm_adjust(per_seed_p_raw)):
            per_seed_mcnemar[s]["p_holm_within_seeds"] = p_mc_adj

        vh = np.asarray(vortex_sse_hodge, dtype=float)
        vi = np.asarray(vortex_sse_iso, dtype=float)
        vl = np.asarray(vortex_sse_low, dtype=float)
        md_vi, lo_vi, hi_vi = paired_bootstrap_ci(vi - vh, n_boot=10000, seed=2026)
        md_vl, lo_vl, hi_vl = paired_bootstrap_ci(vl - vh, n_boot=10000, seed=2026)
        p_vi = float(wilcoxon(vi - vh, alternative="two-sided").pvalue)
        p_vl = float(wilcoxon(vl - vh, alternative="two-sided").pvalue)
        adj_mt = holm_adjust([p_wilcoxon_3seed, p_vi, p_vl])
        mt_inference = {
            "heldout_480_loops_harmonic_minus_hodge_pp": {
                "harmonic_acc_pct": float(100.0 * harm_arr.mean()),
                "hodge_mean_acc_pct": float(100.0 * hodge_arr.mean()),
                "mean_diff_pp": loop_md,
                "ci95_pp": [loop_lo, loop_hi],
                "paired_test": "3-seed paired Wilcoxon signed-rank on 480 held-out loops",
                "p_raw": p_wilcoxon_3seed,
                "p_holm": adj_mt[0],
                "per_seed_mcnemar": per_seed_mcnemar,
            },
            "heldout_180_vortex_signals_mse_reduction_vs_conflated_lg": {
                "mean_mse_hodge": float(vh.mean()),
                "mean_mse_conflated": float(vi.mean()),
                "mean_mse_reduction": md_vi,
                "ci95_mse_reduction": [lo_vi, hi_vi],
                "p_raw": p_vi,
                "p_holm": adj_mt[1],
            },
            "heldout_180_vortex_signals_mse_reduction_vs_low_hodge": {
                "mean_mse_hodge": float(vh.mean()),
                "mean_mse_low_hodge": float(vl.mean()),
                "mean_mse_reduction": md_vl,
                "ci95_mse_reduction": [lo_vl, hi_vl],
                "p_raw": p_vl,
                "p_holm": adj_mt[2],
            },
        }

    out = {
        "seeds": seeds,
        "hhd_target_energy_fractions": hhd_diagnostics,
        "isotropic_imputation_control": iso,
        "anisotropic_constitutive_operator": aniso,
        "paired_10seed_contrasts": contrasts,
        "mesh_transfer_paired_inference": mt_inference,
    }
    out_path = ROOT / "results" / "anisotropic_constitutive_control.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Simplicial Control] Saved {out_path} in {time.perf_counter() - t0:.1f}s")
    for c in contrasts:
        print(
            f"  {c['contrast']}: {c['mean_a']:.4f} vs {c['mean_b']:.4f} | "
            f"diff={c['mean_diff']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | Holm p={c['p_holm']:.4g}"
        )


if __name__ == "__main__":
    main()
