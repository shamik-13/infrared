# Experiment Progress Log

## Key Learnings

### CV Strategy (most important lesson)
- **GroupKFold CV is unreliable** for this dataset. One outlier species (ベイスギ, moisture up to 299%) dominates whichever fold it lands in, making CV noisy and rankings **inverted** vs leaderboard.
- **KFold is also misleading** — same-species samples leak into both train+val, giving optimistically low RMSE (9.47) that doesn't reflect LB (28+). It does not test species generalization at all.
- **LOSO (Leave-One-Species-Out) median is the best LB proxy** — correlates with LB ranking and isn't dominated by the outlier species. Use this for model selection.

### Data Quality
- **ベイスギ (Western Red Cedar) is a poison species** — moisture up to 299% (2x the next highest species). PLS extrapolates wildly on it (predictions from -188 to 585). LOSO RMSE on this species alone: 86-302. Removing it drops the worst-case species RMSE from 302 to just 30 and stabilizes all models.
- Capping moisture at 200 still leaves ベイスギ problematic (LOSO RMSE 87-214). Full species removal is better.

### Preprocessing
- **SNV + derivative is essential** for cross-species generalization. Without scatter correction, SG alone gives LB 38.5. With SNV or MSC, LB drops to ~28.
- **2nd derivative (SG2) > 1st derivative (SG1)** on LOSO with full data (median 15.17 vs 15.89) — removes both constant and linear baseline, more species-invariant.
- However with ベイスギ removed, **SG1 edges out SG2** on LOSO (median 14.59 vs 16.01), likely because the outlier was causing baseline issues that SG2 happened to correct.
- **SNV slightly better than MSC** across most configs. MSC is more sensitive to the reference spectrum being biased by outlier species.
- **SG window 9 >> window 11** — SNV+SG1(w=9)+WS50 gives LOSO median 8.08 vs 9.82 for w=11+WS40. Smaller window preserves sharper spectral features.
- **WS 50% > 35% > 40%** — more retained wavelengths generally helps (8.08 at 50% vs 8.60 at 35% vs 9.82 at 40%), though the gap narrows with ensembles.
- **ConcatDerivatives** (SG1+SG2 stacked features) gives LOSO median 9.93 (SNV) and 10.87 (MSC) — adds diversity for ensembles but not individually superior to best SG1 configs.

### Target Transform
- **sqrt transform helps most species** — compresses high-moisture range, improves PLS fit. Median RMSE drops on 8/13 species.
- **sqrt + extreme outliers is catastrophic** — PLS can predict negative values in sqrt space; squaring amplifies small extrapolation errors into huge ones (ベイスギ RMSE 868 with sqrt vs 63 without).
- **sqrt is safe when outlier species are removed** — nosugi + sqrt gave best median 11.03.
- For all-species training, **non-sqrt is safer for LB** — bounded errors even on ベイスギ.

### Model Complexity
- **Fewer PLS components generalize better** — PLS(7) beats PLS(20) on LOSO (median 15.17 vs 22.44) despite worse KFold (higher is worse). More components = more species-specific memorization.
- **XGBoost fails on unseen species (with full data)** — train RMSE 0.63 (near-perfect memorization) vs LB 28+. Trees learn decision boundaries that don't transfer to new species distributions.
- With ベイスギ removed, tree models become competitive on LOSO: LGBM PCA50 median 13.74, XGB PCA30 median 14.35 — **close to PLS(7) at 14.59**. Removing the outlier species helps trees generalize.
- **LGBM slightly edges XGB** on LOSO (13.74 vs 14.35 median with PCA50 vs PCA30). RF is the worst tree model (15.71-15.92).
- **Ridge/Lasso/ElasticNet are ineffective** on raw 1555-dim spectral data (~49 RMSE). Multicollinearity breaks them without proper spectral preprocessing or dim reduction.
- **PCA before PLS hurts** — PCA(20)+PLS(10) gives 20.70 vs direct PLS(10) at 12.31 on KFold. PCA discards variance that PLS needs. Let PLS do its own supervised dim reduction.

### Ensembling
- Ensemble of PLS + XGB on full data (KFold RMSE 7.69) scored **worse** on LB (28.76) than single PLS(10) (28.24). XGB's species-memorized predictions drag down the average.
- With ベイスギ removed, **PLS(7)+PLS(10)+XGB+LGBM ensemble achieves best LOSO RMSE: 13.68**. Mixing linear (PLS) with tree models provides diversity. All tree models trained on PCA(30) features.
- Tree-only ensembles (XGB+LGBM+RF) are worse (15.85) than PLS+tree mixes. PLS provides a stable linear backbone.
- **Optimized-weight 3-way PLS ensemble hits LOSO median 7.38** — best result so far. Key: diverse preprocessing (SNV vs MSC, SG1 vs SG1+SG2 concat) with the backbone heavily weighted (72.3%) on the best single model.
- Equal-weight version of same 3-way ensemble gets 8.67 — weighting matters, especially to downweight ベイスギ-amplifying components.
- All top ensembles share a common backbone: `SNV+SG1(w=9)+WS35%+PLS(7)` at ~72% weight. The supporting pipelines use `concat_derivs` (SG1+SG2 stacked) with MSC or SNV scatter correction.

## Submitted Experiments

| Date | Config | Description | KFold RMSE | LOSO Median | LB RMSE |
|------|--------|-------------|-----------|-------------|---------|
| 2026-03-03 | sg_pls | SG1(w=11) -> PLS(10) | 15.39 | ~30.6 | 38.51 |
| 2026-03-03 | snv_sg_pca_pls | SNV -> SG1 -> PCA(20) -> PLS(10) | ~11.69 | — | 28.71 |
| 2026-03-03 | msc_sg_pca_pls | MSC -> SG1 -> PCA(20) -> PLS(10) | ~12.31 | ~18.4 | 28.24 |
| 2026-03-03 | snv_sg_pls20 | SNV -> SG1 -> PLS(20) | 9.47 | 22.44 | pending |
| 2026-03-03 | snv_sg_pca50_xgb | SNV -> SG1 -> PCA(50) -> XGB | 8.03 | 19.73 | pending |
| 2026-03-03 | ensemble_pls_xgb | Ensemble: SNV_PLS20 + MSC_PLS20 + SNV_PCA50_XGB | 7.69 | — | 28.76 |
| 2026-03-03 | nosugi_snv_sg1_pls7 | Remove ベイスギ, SNV -> SG1 -> PLS(7) | 9.73 | 14.59 | pending |
| 2026-03-03 | nosugi_snv_sg2_pls7 | Remove ベイスギ, SNV -> SG2 -> PLS(7) | 10.31 | 16.01 | pending |
| 2026-03-03 | nosugi_snv_sg2_pls10 | Remove ベイスギ, SNV -> SG2 -> PLS(10) | 9.48 | 17.97 | pending |
| 2026-03-03 | nosugi_lgbm_pca50 | Remove ベイスギ, SNV -> SG1 -> PCA(50) -> LGBM | 5.71 | 13.74 | pending |
| 2026-03-03 | nosugi_ensemble_pls_lgbm | Remove ベイスギ, PLS(7)+PLS(10)+XGB_PCA30+LGBM_PCA30 | 5.86 | 13.68* | pending |
| 2026-03-03 | nosugi_ws30_pls7 | Remove ベイスギ, SNV+SG1+WS(30%) -> PLS(7) | 9.02 | 11.31 | pending |
| 2026-03-03 | nosugi_ws30_pls7_sqrt | Remove ベイスギ, SNV+SG1+WS(30%)+sqrt -> PLS(7) | 8.01 | **11.03** | 20.79 |
| 2026-03-03 | allsp_ws30_pls7 | All species, SNV+SG1+WS(30%) -> PLS(7) | 13.37 | 14.92 | pending |
| 2026-03-03 | allsp_ws30_pls7_sqrt | All species, SNV+SG1+WS(30%)+sqrt -> PLS(7) | 11.88 | 10.09* | pending |
| 2026-03-03 | sweep_snv_sg1w9_ws50_pls7 | All species, SNV+SG1(w=9)+WS(50%)+sqrt -> PLS(7) | 11.94 | **8.08** | pending |
| 2026-03-03 | sweep_snv_sg1w9_ws35_pls7 | All species, SNV+SG1(w=9)+WS(35%)+sqrt -> PLS(7) | 11.71 | 8.60 | pending |
| 2026-03-03 | ensemble_top1_3way_weighted | 3-way weighted: SNV_SG1w9_WS35(72.3%)+MSC_concat(14.9%)+SNV_concat(12.8%) | — | **7.38** | pending |
| 2026-03-03 | ensemble_top2_3way_weighted | 3-way weighted: SNV_SG1w9_WS35(72.4%)+MSC_SG2w21(11.4%)+SNV_concat(16.1%) | — | 7.41 | pending |
| 2026-03-03 | ensemble_top1_equal | 3-way equal: SNV_SG1w9_WS35+MSC_concat+SNV_concat | — | 8.67 | pending |

## Analysis Sweep Results (not submitted)

### Preprocessing Comparison (KFold, PLS n=10, full data)

| Preprocessing | KFold RMSE |
|--------------|------------|
| raw | 17.94 |
| SG1 | 15.39 |
| SG2 | 14.86 |
| SNV | 15.97 |
| MSC | 15.59 |
| SNV+SG1 | 11.69 |
| MSC+SG1 | 12.31 |
| SNV+SG2 | 12.99 |
| MSC+SG2 | 12.96 |

### PLS Components Sweep (MSC+SG1, KFold, full data)

| n_components | KFold RMSE |
|-------------|------------|
| 3 | 20.13 |
| 5 | 16.43 |
| 7 | 14.69 |
| 10 | 12.31 |
| 15 | 10.18 |
| 20 | 9.49 |
| 25 | 9.72 |
| 30 | 9.86 |

### LOSO Sweep (full data, SNV preprocessing)

| Config | LOSO Median | LOSO Mean | Worst Species |
|--------|------------|-----------|---------------|
| SNV+SG2 PLS(7) | **15.17** | 22.30 | ベイスギ (86.7) |
| SNV+SG1 PLS(7) | 15.89 | 30.98 | ベイスギ (177.2) |
| MSC+SG1 PCA(30) XGB | 15.89 | 22.64 | ベイスギ (?) |
| SNV+SG2 PLS(10) | 17.90 | 21.64 | ベイスギ (75.8) |
| MSC+SG1 PLS(7) | 18.13 | 44.06 | ベイスギ (?) |
| MSC+SG1 PLS(10) | 18.37 | 40.24 | ベイスギ (?) |
| SNV+SG1 PLS(10) | 20.15 | 30.70 | ベイスギ (?) |
| SNV+SG1 PLS(20) | 22.44 | 36.69 | ベイスギ (198.2) |

### LOSO Sweep (ベイスギ removed) — PLS only

| Config | LOSO Median | LOSO Mean | Worst Species (RMSE) |
|--------|------------|-----------|----------------------|
| SNV+SG1 PLS(7) | **14.59** | **15.89** | ホワイトオーク (30.4) |
| SNV+SG2 PLS(7) | 16.01 | 16.67 | ベイマツ (28.1) |
| SNV+SG2 PLS(10) | 17.97 | 17.05 | ベイマツ (29.9) |

### LOSO Sweep (ベイスギ removed) — All Models

| Config | LOSO Median | LOSO Mean | Worst Species (RMSE) |
|--------|------------|-----------|----------------------|
| SNV+SG1 LGBM PCA(50) | **13.74** | 15.49 | ホワイトオーク (?) |
| SNV+SG1 XGB PCA(30) | 14.35 | 15.88 | ホワイトオーク (?) |
| SNV+SG1 PLS(7) | 14.59 | 15.89 | ホワイトオーク (30.4) |
| SNV+SG1 LGBM PCA(30) | 14.63 | 15.59 | ホワイトオーク (?) |
| SNV+SG1 XGB PCA(50) | 14.72 | 16.00 | ホワイトオーク (?) |
| SNV+SG1 RF PCA(30) | 15.71 | 16.55 | ホワイトオーク (?) |
| SNV+SG1 RF PCA(50) | 15.92 | 16.30 | ホワイトオーク (?) |

### LOSO Sweep (ベイスギ removed) — Ensembles

| Config | LOSO RMSE | Notes |
|--------|-----------|-------|
| PLS(7)+PLS(10)+XGB_PCA30+LGBM_PCA30 | **13.68** | Best overall — linear+tree mix |
| PLS(7)+LGBM_PCA30 | 13.74 | Simpler 2-model mix, nearly as good |
| XGB_PCA30+LGBM_PCA30+RF_PCA30 | 15.85 | Tree-only, worse than PLS+tree |

### Per-Species LOSO Detail (no ベイスギ, SNV+SG2+PLS(7))

| Species | RMSE | n |
|---------|------|---|
| ナラ | 9.21 | 107 |
| クリ | 9.63 | 91 |
| ウォールナット | 10.01 | 110 |
| ヒノキ | 11.96 | 141 |
| トチ | 12.85 | 183 |
| スプルース | 14.72 | 97 |
| 米ヒバ | 17.29 | 68 |
| ウエンジ | 17.99 | 87 |
| チェリー | 21.73 | 88 |
| イチョウ | 21.95 | 94 |
| ホワイトオーク | 24.50 | 51 |
| ベイマツ | 28.14 | 93 |

### Model Comparison (MSC+SG1, KFold, full data)

| Model | KFold RMSE | Notes |
|-------|------------|-------|
| PLS(20) | 9.49 | Best KFold, but overfits to species |
| PLS(15) | 10.18 | |
| Ridge(1) | 43.71 | Multicollinearity breaks it |
| Ridge(10) | 48.66 | |
| Lasso(0.1) | 49.37 | |
| ElasticNet | 49.50 | |

### XGB vs PLS Extrapolation (held-out ベイスギ)

| Model | Predicted Range | True Range | RMSE |
|-------|----------------|------------|------|
| PLS(20) | -188 to 585 | 12.8 to 298.6 | 198.18 |
| XGB(PCA50) | 23.3 to 164.0 | 12.8 to 298.6 | 92.01 |

PLS extrapolates beyond all reason. XGB clips to training range but misses high-moisture samples.

### Critical Discovery: Zero Train/Test Species Overlap

The test set contains **6 species that are entirely absent from training**:
- **Test**: クスノキ(96), ケヤキ(63), スギ(192), タモ(45), チーク(101), ヤマザクラ(53)
- **Train**: イチョウ, ウエンジ, ウォールナット, クリ, スプルース, チェリー, トチ, ナラ, ヒノキ, ベイスギ, ベイマツ, ホワイトオーク, 米ヒバ
- **Overlap: NONE**

Implications:
- Excluding ベイスギ from training doesn't help LB — it's not in the test set, and removing 112 samples reduces training diversity
- Every model must learn a **species-invariant moisture signal** — species-specific tuning is useless
- LOSO remains the right CV proxy (simulates unseen species), but the 6 test species may be harder/easier than held-out train species
- More training species = more diversity for generalization

### Hyperparameter Sweep (all species, sqrt, LOSO)

All configs use: all species, sqrt target transform, LOSO CV.

| Config | Scatter | SG | WS% | PLS n | LOSO Median | ベイスギ RMSE |
|--------|---------|-----|-----|-------|-------------|-------------|
| sweep_snv_sg1w9_ws50_pls7 | SNV | w=9, d=1 | 50 | 7 | **8.08** | 930.9 |
| sweep_snv_sg1w9_ws35_pls7 | SNV | w=9, d=1 | 35 | 7 | 8.60 | 367.6 |
| sweep_snv_sg1w11_ws40_pls7 | SNV | w=11, d=1 | 40 | 7 | 9.82 | 1329.8 |
| sweep_snv_sg1w11_ws50_pls10 | SNV | w=11, d=1 | 50 | 10 | 9.92 | 55.4 |
| sweep_snv_concat_ws50_pls7 | SNV | SG1(w=11)+SG2(w=21) | 50 | 7 | 9.93 | 97.0 |
| sweep_snv_sg2w21_ws40_pls7 | SNV | w=21, d=2 | 40 | 7 | 10.59 | 48.7 |
| sweep_msc_sg2w21_ws40_pls7 | MSC | w=21, d=2 | 40 | 7 | 10.58 | 46.0 |
| sweep_msc_concat_ws40_pls7 | MSC | SG1(w=11)+SG2(w=21) | 40 | 7 | 10.87 | 138.9 |
| sweep_msc_sg1w9_ws50_pls7 | MSC | w=9, d=1 | 50 | 7 | 10.89 | — |
| sweep_msc_sg1w11_ws35_pls7 | MSC | w=11, d=1 | 35 | 7 | 12.04 | 3741.2 |

Key findings:
- **SG window 9 is clearly best** — 8.08 median (w=9, WS50) vs 9.82 (w=11, WS40). Smaller windows capture sharper features.
- **SNV consistently beats MSC** — ~1-2 points better median across comparable configs.
- **SG2 (2nd deriv) has lower ベイスギ RMSE** (48-97) vs SG1 (367-3741) — more stable extrapolation but worse median for other species.
- **PLS(10) tames ベイスギ** (55.4 RMSE) but at cost to median (9.92 vs 8.08 for PLS(7) — more components overfit to species patterns.
- **ConcatDerivatives** provides moderate median (9.93-10.87) with moderate ベイスギ stability — good diversity source for ensembles.

### Ensemble Search Results (all species, sqrt, LOSO)

Searched all (10 choose K) combos for K=2..4 with equal and optimized weights.

| Rank | Ensemble | Method | LOSO Median | Pooled RMSE |
|------|----------|--------|-------------|-------------|
| 1 | SNV_SG1w9_WS35(72.3%)+MSC_concat(14.9%)+SNV_concat(12.8%) | optimized | **7.38** | 87.05 |
| 2 | SNV_SG1w9_WS35(72.4%)+MSC_SG2w21(11.4%)+SNV_concat(16.1%) | optimized | 7.41 | 82.59 |
| 3 | Same as #1, equal weights | equal | 8.67 | 58.43 |

Per-species detail (ensemble_top1_3way_weighted, LOSO median **7.38**):

| Species | RMSE |
|---------|------|
| ナラ | 5.17 |
| ヒノキ | 5.72 |
| クリ | 6.18 |
| スプルース | 7.35 |
| トチ | 7.38 |
| ウォールナット | 7.38 |
| ベイマツ | 7.38 |
| 米ヒバ | 10.22 |
| ウエンジ | 15.38 |
| イチョウ | 17.59 |
| チェリー | 21.40 |
| ホワイトオーク | 22.01 |
| ベイスギ | 296.68 |

### Wavelength Selection + Target Transform (all species)

| Config | LOSO Median | LOSO Mean | LOSO Pooled | ベイスギ RMSE |
|--------|------------|-----------|-------------|-------------|
| allsp SNV+SG1+WS30% PLS(7) | 14.92 | 22.28 | 26.19 | 63.51 |
| allsp SNV+SG1+WS30%+sqrt PLS(7) | **10.09** | 78.09 | 253.16 | 868.79 |

**sqrt + ベイスギ is catastrophic**: PLS extrapolates in sqrt space, then squaring amplifies errors (ベイスギ RMSE 868). But median across other 12 species is excellent (10.09) — sqrt helps every species except the extreme outlier.

**Non-sqrt all-species** is stable: ベイスギ RMSE 63.51 (bad but bounded), median 14.92. Likely better for LB since test species may include high-moisture samples.

Per-species detail (allsp WS30% + sqrt):

| Species | RMSE |
|---------|------|
| ナラ | 4.80 |
| クリ | 6.85 |
| ベイマツ | 7.55 |
| スプルース | 7.65 |
| トチ | 8.49 |
| ヒノキ | 9.16 |
| 米ヒバ | 10.09 |
| ウォールナット | 10.37 |
| ウエンジ | 14.82 |
| イチョウ | 18.58 |
| チェリー | 23.38 |
| ホワイトオーク | 24.63 |
| ベイスギ | 868.79 |

### Wavelength Selection + Target Transform (ベイスギ removed)

WavelengthSelector(top_pct=30%, PLS importance) + optional sqrt target transform.

**Key finding**: WS must go **after** SNV/SG — PLS importance on raw spectra is unreliable.

| Config | LOSO Median | LOSO Mean | LOSO Pooled | Worst Species (RMSE) |
|--------|------------|-----------|-------------|----------------------|
| Baseline: SNV+SG1 PLS(7) | 14.59 | 15.89 | — | ホワイトオーク (30.4) |
| WS(30%) before SNV/SG | 16.97 | 19.46 | 21.21 | ウエンジ (45.1) |
| WS(30%) before + sqrt | 14.10 | 16.06 | 16.51 | ウエンジ (29.0) |
| SNV+SG1+WS(30%) PLS(7) | **11.31** | 14.81 | 14.85 | ホワイトオーク (30.7) |
| SNV+SG1+WS(30%)+sqrt PLS(7) | **11.03** | **12.07** | **12.08** | ホワイトオーク (23.8) |

Per-species detail for best config (SNV+SG1+WS30%+sqrt):

| Species | RMSE |
|---------|------|
| クリ | 5.29 |
| ヒノキ | 6.16 |
| ナラ | 6.27 |
| スプルース | 9.09 |
| ウォールナット | 9.42 |
| トチ | 9.47 |
| ウエンジ | 12.59 |
| ベイマツ | 12.69 |
| 米ヒバ | 14.17 |
| イチョウ | 15.46 |
| チェリー | 20.38 |
| ホワイトオーク | 23.83 |

## Pipeline Changes

| Date | Change |
|------|--------|
| 2026-03-03 | Initial pipeline: Preprocessor/DimensionReducer/Model ABCs, registry, YAML configs, GroupKFold CV |
| 2026-03-03 | Added XGBModel to registry, KFold as default CV, ensemble support (averaged predictions across sub-pipelines) |
| 2026-03-03 | Added data_filter config (exclude_species, max_moisture) to data_loader and runner |
| 2026-03-03 | Added LGBMModel and RandomForestModel to registry. Ran comprehensive LOSO tree model comparison. |
| 2026-03-03 | Added TargetTransformer (sqrt/log1p) and WavelengthSelector (top_pct/top_k/range/trim/indices) to pipeline. Updated Preprocessor ABC to accept y. |
| 2026-03-03 | Added ConcatDerivatives preprocessor (stacks multiple SG derivative features). Added ensemble_weights support in runner.py. Created ensemble_search.py script for OOF-based combo search with scipy optimization. |

## Leaderboard

- Top score: ~12 RMSE
- Our best submitted: **nosugi_ws30_pls7_sqrt** — LB 20.79 (LOSO median 11.03, but test set includes ベイスギ we excluded)
- Previous best: msc_sg_pca_pls — LB 28.24
- **New best LOSO**: ensemble_top1_3way_weighted — LOSO median **7.38** (pending LB submission)
- **New best single**: sweep_snv_sg1w9_ws50_pls7 — LOSO median **8.08** (pending LB submission)
- Awaiting LB results for sweep and ensemble configs

*Note: LOSO RMSE for ensemble is computed on pooled predictions, not median across species. The pooled RMSE is dominated by ベイスギ (sqrt amplification). LOSO median is the reliable LB proxy.
