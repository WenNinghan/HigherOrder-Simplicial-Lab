# HigherOrder-Simplicial-Lab

Edge flows on triangulated surfaces and higher-order networks decompose orthogonally into irrotational gradients, divergence-free curls, and cavity-circulating harmonic modes. Whether a Hodge convolutional network outperforms simpler linear or graph-based estimators depends on which of those subspaces carries the target signal and whether the generating subspace is low-dimensional or spatially localized. This repository evaluates discrete Helmholtz–Hodge operators, orientation-equivariant simplicial message passing, matched tied-$`L_1`$ controls, and 2-simplex contagion dynamics across planar punctured meshes.

## 1. Discrete Hodge operators and orientation-equivariant filters

For an oriented 2-simplicial complex $`\mathcal{K} = (\mathcal{V}, \mathcal{E}, \mathcal{T})`$ with signed boundary matrices $`B_1 \in \{-1, 0, +1\}^{N_0 \times N_1}`$ and $`B_2 \in \{-1, 0, +1\}^{N_1 \times N_2}`$, the chain identity $`B_1 B_2 = 0`$ implies $`L_{1,\mathrm{down}} L_{1,\mathrm{up}} = 0`$ for

```math
L_0 = B_1 B_1^\top, \qquad L_1 = \underbrace{B_1^\top B_1}_{L_{1,\mathrm{down}}} + \underbrace{B_2 B_2^\top}_{L_{1,\mathrm{up}}}, \qquad \mathbb{R}^{N_1} = \mathrm{im}(B_1^\top) \oplus \mathrm{im}(B_2) \oplus \ker(L_1).
```

On the reference two-hole complex ($`N_0 = 103`$, $`N_1 = 244`$, $`N_2 = 140`$, $`\beta_0 = 1`$, $`\beta_1 = 2`$; `simplicial_lab/hodge.py`), decomposing $`f = f_{\mathrm{grad}} + f_{\mathrm{curl}} + f_{\mathrm{harm}}`$ yields maximum pairwise inner-product error $`7.41 \times 10^{-16}`$, Parseval residual $`8.88 \times 10^{-16}`$, $`\lVert B_2^\top f_{\mathrm{grad}} \rVert_\infty = 1.39 \times 10^{-17}`$, and $`\lVert B_1 f_{\mathrm{curl}} \rVert_\infty = 2.78 \times 10^{-17}`$ (`results/benchmark_summary.json`).

![Discrete Helmholtz–Hodge decomposition on the 244-edge two-hole complex](assets/helmholtz_hodge_decomposition.png)

Each layer of `HodgeSimplicialNN` (`simplicial_lab/models.py`) applies separate bias-free polynomial filters to normalized $`\hat{L}_{1,\mathrm{down}}`$ and $`\hat{L}_{1,\mathrm{up}}`$ with odd $`\tanh`$ activations and a harmonic readout $`U_{\mathrm{harm}} U_{\mathrm{harm}}^\top`$:

```math
H^{(l+1)} = H^{(l)} + \tanh\!\left( H^{(l)} W_0^{(l)} + (M \odot H^{(l)}) W_{\mathrm{obs}}^{(l)} + \sum_{k=1}^K \hat{L}_{1,\mathrm{down}}^k H^{(l)} W_{\mathrm{down},k}^{(l)} + \sum_{k=1}^K \hat{L}_{1,\mathrm{up}}^k H^{(l)} W_{\mathrm{up},k}^{(l)} \right).
```

Under any diagonal edge-orientation gauge $`D = \mathrm{diag}(\pm 1)`$ transforming $`(x, B_1, B_2) \mapsto (Dx, B_1 D, D B_2)`$, the edge prediction transforms covariantly as $`D \hat{y}`$ (maximum discrepancy $`6.11 \times 10^{-16}`$ in `float64` and $`0.0`$ in `float32`).

---

## 2. Three empirical regimes: where analytical and linear baselines win versus where decoupled Hodge filtering helps

### 2.1 Homology loop classification across unseen meshes (`Harmonic Centroid` > `HodgeSimplicialNN`)

Training on a $`13 \times 9`$ two-hole source mesh (`244` edges, three seeds `42`, `101`, `202`) and evaluating frozen weights on three unseen two-hole meshes (`coarse` `212` edges, `shifted` `398` edges, `fine` `474` edges; `160` fresh test loops per mesh = `480` held-out loops, `scripts/evaluate_mesh_transfer.py`) separates global homology from learned message passing:

| Method | Source (`244` edges) | Coarse (`212` edges) | Shifted (`398` edges) | Fine (`474` edges) | Held-out mean (`480` loops) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Harmonic Centroid` (2 coordinates) | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% (480/480) |
| `HodgeSimplicialNN` | 93.96% | 85.42% | 72.08% | 75.00% | 77.50% |
| `EdgeLineGraphGCN` (conflated unsigned LG / $`L_1`$) | 58.75% | 52.08% | 35.21% | 42.29% | 43.19% |
| `EdgeMLP` (cavity pooling only) | 54.37% | 46.67% | 34.38% | 36.46% | 39.17% |
| `NodeGCN` ($`L_0`$ gradient difference) | 24.17% | 25.42% | 28.12% | 25.63% | 26.39% |

When ordered hole correspondence is known across meshes and perturbations lie strictly in $\mathrm{im}(B_1^\top) \oplus \mathrm{im}(B_2)$ (exact algebraic orthogonality to $\ker(L_1)$; optional unstructured `edge_noise_std > 0` is supported in `generate_homotopy_trajectory_dataset` for noise-robustness testing), projecting edge trajectories onto the two-dimensional harmonic basis $`\ker(L_1)`$ classifies all **480/480** held-out loops (`+22.50` percentage points over `HodgeSimplicialNN`, 95% paired bootstrap CI `19.44–25.63`, 3-seed paired Wilcoxon Holm-adjusted $`p = 5.10 \times 10^{-32}`$; per-seed exact McNemar discordant counts `107/0`, `131/0`, and `86/0` across seeds `42`, `101`, `202`, all $`p \lt 10^{-25}`$).

### 2.2 Low-mode synthetic flows versus full-rank localized vortices (`40%` missing edges)

In the original same-mesh benchmark (`results/linear_imputation_control.json`, `results/benchmark_table.csv`), synthetic flows lie in a 10-to-22-mode subspace. Fitting an empirical SVD basis to the 150 complete training flows recovers missing entries with $`R^2 = 0.99983\text{--}0.99993`$, exceeding `HodgeSimplicialNN` (`0.9132–0.9731`). Two baseline mechanisms are explicitly recorded in `results/benchmark_table.csv`: (i) on 100% pure solenoidal flows ($`\eta_{\mathrm{sol}} = 100\%`$), `NodeGCN` predictions lie strictly in $`\mathrm{im}(B_1^\top)`$ so full-complex $`R^2_{\mathrm{overall}} = -0.2447 \le 0`$, even though binary masking induces artificial vertex divergence $`B_1 x_{\mathrm{obs}} = -B_1 f_{\mathrm{miss}}`$ that yields positive `missing_r2 = 0.4716` at the cost of reverse flows on observed edges; and (ii) bias-free odd `EdgeMLP` predicts identically `0.0` on all zero-masked edges (`missing_r2 ≈ 0.000`), acting as a topology-free zero-imputation sanity floor.

Across meshes of unequal edge counts (`212`, `398`, `474`) where a fixed-dimension source SVD cannot transfer, behavior splits between smooth low-mode flows and scale-invariant full-rank localized vortices (`effective rank 168–170`, HHD share `~25%` gradient / `~57%` curl / `~18%` harmonic across all four meshes with odd saturation $`\tanh(1.35 f) + 0.45 f`$):

| Flow regime & method | Source (`244`) | Coarse (`212`) | Shifted (`398`) | Fine (`474`) |
| --- | ---: | ---: | ---: | ---: |
| Smooth 22-mode $`R^2`$ · Known 22-mode basis | 0.9998 | 0.9998 | 0.9999 | 0.9999 |
| Smooth 22-mode $`R^2`$ · `HodgeSimplicialNN` | 0.9256 | 0.9063 | 0.9386 | 0.9397 |
| Smooth 22-mode $`R^2`$ · 32 target low Hodge modes (val-selected) | 0.6420 | 0.6209 | 0.7007 | 0.7046 |
| Localized vortex $`R^2`$ · Source training SVD (rank 64, fixed dim) | 0.8031 | — | — | — |
| Localized vortex $`R^2`$ · `HodgeSimplicialNN` | 0.7865 | 0.7522 | 0.7978 | 0.8170 |
| Localized vortex $`R^2`$ · `EdgeLineGraphGCN` | 0.2444 | 0.2113 | 0.2790 | 0.3054 |
| Localized vortex $`R^2`$ · 8 target low Hodge modes (val-selected) | 0.1008 | 0.1301 | 0.1462 | 0.1601 |
| Localized vortex $`R^2`$ · `NodeGCN` ($`\mathrm{im}(B_1^\top)`$) | 0.0826 | 0.0785 | 0.0821 | 0.0738 |

On localized eddies, fixed-dimension source SVD (`0.8031`) still edges out `HodgeSimplicialNN` (`0.7865`) on the 244-edge source mesh itself, but cannot transfer to unseen meshes with different edge counts. Meanwhile, validation-selected **8-mode** low-Hodge spectral completion reaches only $`R^2 \in [0.1008, 0.1601]`$, and frozen `HodgeSimplicialNN` reduces per-signal missing-edge MSE across the 180 held-out test signals by `0.523` (`95%` CI `0.507–0.539`, Holm-adjusted $`p = 5.47 \times 10^{-31}`$) relative to `EdgeLineGraphGCN` and by `0.643` (`95%` CI `0.627–0.659`, Holm-adjusted $`p = 5.47 \times 10^{-31}`$) relative to 8-mode spectral completion.

![Cross-mesh loop classification, smooth 22-mode flows, and localized vortex completion](assets/mesh_transfer.png)

### 2.3 Architecture-matched `Tied-L1` control (`scripts/evaluate_anisotropic_control.py`)

Because `EdgeLineGraphGCN` mixes `75%` unsigned line-graph adjacency with `25%` $`L_1`$ (breaking local $`D = \mathrm{diag}(\pm 1)`$ gauge equivariance) and omits mask gating and harmonic skip paths, `scripts/evaluate_anisotropic_control.py` evaluates a strictly architecture- and parameter-matched orientation-equivariant `TiedL1SimplicialNN` (`simplicial_lab/models.py`, `27,320` parameters vs. `25,696` for `HodgeSimplicialNN`) across 10 paired random seeds on the source (`244` edges) and unseen shifted (`398` edges) meshes with scale-invariant std-normalized harmonic energy (`~17%` isotropic, `~23%` anisotropic; `results/anisotropic_constitutive_control.json`):

| Task (`10` paired seeds, mean ± sample SD) | `HodgeSimplicialNN` (`25.7k`) | `TiedL1SimplicialNN` (`27.3k`) | `Unsigned-LG GCN` (`18.5k`) | `Hodge` minus `Tied-L1` (95% CI) | Holm *p* |
| --- | ---: | ---: | ---: | ---: | ---: |
| Localized imputation, source (`244`) | 0.7175 ± 0.009 | 0.3562 ± 0.021 | 0.1964 ± 0.007 | +0.361 [+0.348, +0.376] | 0.0117 |
| Localized imputation, unseen (`398`) | 0.7599 ± 0.012 | 0.3760 ± 0.022 | 0.2276 ± 0.010 | +0.384 [+0.376, +0.392] | 0.0117 |
| Opposing grad/curl operator, source (`244`) | 0.8633 ± 0.006 | 0.5321 ± 0.021 | 0.3776 ± 0.013 | +0.331 [+0.318, +0.344] | 0.0117 |
| Opposing grad/curl operator, unseen (`398`) | 0.8820 ± 0.004 | 0.5761 ± 0.016 | 0.4011 ± 0.009 | +0.306 [+0.297, +0.315] | 0.0117 |

Restoring gauge-equivariant signed $`L_1`$, mask gating, and harmonic projection raises unseen-mesh $`R^2`$ from `0.2276` (`Unsigned-LG GCN`) to `0.3760` (`TiedL1SimplicialNN`, `+0.148`, Holm-adjusted $`p = 0.0117`$). Nevertheless, decoupling $`\hat{L}_{1,\mathrm{down}}`$ from $`\hat{L}_{1,\mathrm{up}}`$ adds a further `+0.384` on localized missing-edge imputation and `+0.306` under opposing gradient/curl conductivities ($`+1.15 f_{\mathrm{grad}} - 0.95 f_{\mathrm{curl}} + 0.65 f_{\mathrm{harm}}`$), because binary edge masking introduces artificial vertex divergence and triangle curl that cannot be filtered independently by any single polynomial $`p(L_1)`$.

![Low-mode imputation with SVD control and 10-seed architecture-matched Tied-L1 ablation](assets/hodge_snn_benchmark.png)

---

## 3. Simplicial contagion bistability and Hodge spectral filtration

On a 180-node random 2-simplicial complex ($`\langle k_1 \rangle = 17.4`$, $`\langle k_2 \rangle = 6.0`$; Iacopini et al., 2019), pairwise-dominated contagion ($`\lambda_2 = 0.8 \lt 1`$) exhibits a continuous onset whereas strong 2-simplex synergy ($`\lambda_2 = 2.8 \gt 1`$) creates a mean-field saddle-node bifurcation at $`\lambda_{1,c}^{\mathrm{back}} = 2\sqrt{\lambda_2} - \lambda_2 = 0.547`$ with hysteresis width $`\Delta\rho_{\max} = 0.614`$; degree heterogeneity on the quenched complex shifts the pairwise onset leftward to $`\lambda_{1,c}^{\mathrm{quenched}} = \langle k_1 \rangle / \lambda_{\max}(A) = 0.911 \lt 1.0`$ (`results/benchmark_summary.json`). Under Phase 1 fixed-1-skeleton 2-simplex filtration ($`N_1 = 244`$) of the punctured complex, $`\beta_1 = \dim\ker(L_1)`$ drops from `142` to an exact plateau at `2`; Phase 2 non-flipped ear-clipping cavity surgery ($`N_1: 244 \to 255 \to 266`$, minimum cap triangle signed area `0.0120`) steps $`\beta_1: 2 \to 1 \to 0`$ and lifts the lowest sorted eigenvalues $`\lambda_1(L_1), \lambda_2(L_1)`$ to the fully sealed spectral gap `0.0822`.

![Simplicial contagion hysteresis and basin splitting](assets/simplicial_phase_transition.png)

![Betti-1 filtration plateau and lowest sorted eigenvalues of L1](assets/hodge_spectrum_cavity_filling.png)

---

## 4. Reproducibility

```bash
pip install -e ".[dev]"
pytest -q

# Re-run linear SVD control, same-mesh benchmarks, cross-mesh transfer, and 10-seed matched Tied-L1 controls
python scripts/evaluate_linear_imputation.py
python scripts/run_benchmarks.py
python scripts/evaluate_mesh_transfer.py
python scripts/evaluate_anisotropic_control.py

# Regenerate all five 600-DPI figures (single source of truth for assets/*.png) with programmatic QA checks
python scripts/generate_figures.py
```

## References

1. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
2. Iacopini, I., Petri, G., Barrat, A., & Latora, V. (2019). Simplicial models of social contagion. *Nature Communications*, 10, 2485.
3. Lim, L.-H. (2020). Hodge Laplacians on graphs. *SIAM Review*, 62(3), 685–715.
4. Schaub, M. T., Benson, A. R., Horn, P., Lippner, G., & Jadbabaie, A. (2020). Random walks on simplicial complexes and the normalized Hodge 1-Laplacian. *SIAM Review*, 62(2), 353–391.

## License

MIT License (`LICENSE`).
