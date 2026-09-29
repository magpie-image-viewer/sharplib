# sharp research notes

These are the development notes behind the library: how each feature works, how the models were
fitted and evaluated, speed measurements, and the experiments that were tried and not merged. They were
written while the library was developed for the Canon EOS R5 Mark II culling tools in Magpie, and many
test sets in them are bird photographs; the library itself is not specific to any subject.

The figures refer to local test sets (CR3 raws and rating files) that are not part of this repository.
Paths use the placeholders of the research tools: `$MAGPIE_RAWS` (CR3 root), `$MAGPIE_DATA` (bulk work data)
and `$MAGPIE_BATCHES` (newer CR3 batches); see "Research tools" in the [README](../README.md).
The public interface is described in [API.md](API.md).

## Version history

Version 2 added noise-robust features (`noise_ref`, `es_n50/75`, `es_c50/75`,
`hf_n`, `hp_n`) and made a model on them the default (`SHARP_MODEL_CONTRAST`, no ISO term). The
version-1 features and model are still computed and available (`sharp_model_legacy`).
Version 3 (this version) caps the per-frame grain estimate at 4x the camera's NR-off grain at the
frame's ISO (textured boxes without flat blocks no longer read their texture as grain; "Grain cap"),
refits the default model on the capped features, and adds a texture measure (`tx`, `tx_ok`,
`tx_s`, `p_tex`) that gives boxes without edge tiles a `p_sharp` instead of NaN ("Texture measure").
The four new fields are appended to `sharp_features`, so the struct is larger than in version 2.
Within version 3, clipped 16 px blocks were later left out of the noise and grain estimates (no
layout change; "Clipped blocks in the noise estimate").

## Method (versions 2 and 3)

The problem at high ISO: every fine-scale sharpness statistic rises with grain. fa4's steepness
and hf statistics both drift between ISO 3200 and 25600 on the same scene, so the legacy model
passes more noisy frames (on the ladder below its pass rate goes from 0.41 to 0.63).

**Noise level function.** The R5 II's embedded JPEG has grain whose variance depends on the grey
level. A fixed template `nlf2[grey]` (relative grain variance per grey level, measured once from
flat patches of real frames with `tools/ladder/noise_model.py`) gives the shape. Per frame, the
grain energy of each operator the features use (the Y - G1 high-pass, the G1 and G2 gradients,
the G0.5 gradient) is measured in the flattest quarter of the 16 px blocks, each block normalised
by `nlf2` at its mean grey, median over the blocks. The grain energy expected at a pixel is that
operator's value times `nlf2` at the pixel's local grey. The correction is therefore measured per
frame (no ISO lookup, so in-camera NR settings do not break it) and applied per pixel (dark and
bright regions get their own grain level).

**Grain cap (`src/grain.cpp`).** The flattest-quarter measurement assumes the crop has flat blocks.
A box full of sharp fine texture (woven fabric, printed paper, plaster) has none, so the measurement
reads the texture and the features subtract real detail. On the second real ISO ladder (in-focus F
and lightly defocused O series of four scenes, NR off) `noise_ref` at ISO 50 - 200 in a 384 px box
was 2.2 - 3.5 (basket F) and 4.2 - 4.7 (printed cutout F) against 0.4 - 0.6 for real grain, and the
sharp cutout scored p 0.39 - 0.54. Each measured operator energy is therefore capped at
`grain_cap` = 4 times the camera's own grain at the frame's ISO with High ISO NR off (twice the grain
sigma). The prior is a compiled table per ISO (50 - 51200, log-log interpolated) and operator,
NLF-normalised, measured as the median over the flat series of both real ISO ladders
(`tools/grain/build_prior.py`, same camera settings as every rated frame: Fine Detail, Sharpness 4,
NR off). In-camera NR only lowers the grain, so an NR-on frame keeps its own, lower measurement: the
cap is an upper bound, not an ISO lookup. The G2-gradient energy (used only by the outline blur's
noise bias) is not capped: its flat-block value is residual scene structure more than grain, even on
flat scenes, so there is no clean prior for it, and capping it cost 0.004 AUC on the rated set. The
ISO passed to `sharp_measure_*` now also enters the measurement; `iso <= 0` disables the cap.
`noise_ref` reports the capped high-pass value. The cap changes 28 of the 837 manifest frames
(8 bursts, ISO 400 - 4000, textured boxes) and costs no measurable time: three alternating AVX-512
runs of `tools/hiso/bench_crops.py` on one core (`taskset -c 2`, k = 5) gave main 5.53 / 5.21 / 5.48 and
this branch 5.19 / 5.25 / 5.42 ms/frame (AVX2 6.32 vs 6.30, scalar 18.49 vs 16.58 in one pair).

Effect (`tools/grain/grain_eval.py`, default coefficients unless stated; real2 = second real ladder,
ISO <= 1600 unless stated; base = main 8b8345c):

| check | base | grain cap |
|---|---|---|
| real2 box384, sharp (F) p mean / min: cutout | 0.45 / 0.39 | 0.72 / 0.62 |
| real2 box384, F p mean / min: basket | 0.26 / 0.18 | 0.29 / 0.21 |
| real2 box384, F p mean / min: cat (flat areas in the box) | 0.74 / 0.51 | 0.74 / 0.51 |
| real2 box384, defocused (O) p max, all ISO: basket / cat / cutout | 0.01 / 0.09 / 0.07 | 0.01 / 0.09 / 0.07 |
| real2 box384, F vs O AUC per scene, ISO <= 1600 / 3200 - 12800 / >= 25600 | 1.00 / 1.00 / 1.00 (cutout 0.75 at >= 25600) | same |
| real2 box384, F p at 25600 / 51200: cat, basket, cutout | 0.61 / 0.23, 0.20 / 0.19, 0.21 / 0.06 | same |
| real2 box192 (one 160 px tile), F p mean: basket / cutout | 0.37 / 0.13 | 0.27 / 0.12 |
| real2 box192, cutout F vs O AUC, ISO <= 1600 | 1.00 | 0.39 |
| real1 box384, series A p at <= 1600 / >= 3200; A vs B/C/D AUC | 0.745 / 0.567; 1.000 | same |
| synthetic ladder, shipped-band pass agreement 3200 / 6400 / 12800 / 25600 | 0.975 / 0.969 / 0.962 / 0.899 | 0.969 / 0.956 / 0.950 / 0.899 |
| full set, AUC of the shipped p (paired, burst bootstrap) | 0.827 | 0.829 [-0.005, +0.013] |
| full set, pass accuracy of the shipped band | 0.763 | 0.775 [+0.000, +0.030] |
| full set, refitted LOBO OOF AUC / accuracy | 0.795 / 0.743 | 0.797 [-0.008, +0.017] / 0.755 [-0.004, +0.032] |
| 48-frame slice, refitted OOF AUC | 0.627 | 0.638 (noise level +-0.07) |

Reading it: the cap fixes the grain estimate (`noise_ref` on the textured F frames at ISO 50 - 200
drops from 2.2 - 4.7 to the cap, 0.86 - 1.14, against 0.4 - 0.6 real grain) and lifts the printed cutout past 0.5; defocused frames do not
rise. The basket stays low because its contrast is small even with no grain subtraction at all
(p 0.44 with the grain set to zero), so the grain was not its limit. The 192 px box has a single
tile, where es_c50 - es_n50 jumps by +-0.02 between adjacent ISO rungs of the same scene; its changes
(both directions per frame) are within that noise, and the cutout's F and O frames all fail there
anyway (p <= 0.44).
The ladder loses 2 frames per rung at 3200 - 12800: two rated-sharp frames (R52_7291, R52_7310,
textured boxes at ISO 400 - 500) newly pass on the clean rung and fall back at the noisier rungs,
where the synthetic grain makes the measurement fall under the cap again. The 25600 rung's synthetic
grain (median `noise_ref` 5.95) is 1.45 times the camera's real grain at 25600 (4.10 on both real
ladders; the rung is extrapolated from the 12800 spectrum), so a cap under 2 x sigma breaks that rung
(k = 1.0 / 1.1 / 1.2 sigma: 0.78 / 0.79 / 0.87). The table above is the hiso-grain branch alone
with the old coefficients. Version 3 ships the model refitted on the capped features
(`tools/hiso/fit_model.py --cols es_c50,es_n50,ob_q25` on the merged build gives the same
coefficients as the branch's proposal, below; LOBO 0.755 [0.705, 0.808], AUC 0.796, against
0.743 / 0.794 before the cap). `SHARP_GRAIN_CAP=k[,mask]` overrides `grain_cap` and the set of
capped operators for experiments (`0` turns the cap off, bit-identical to version 2's features).

On the controlled focus sweeps (R52_8000 - 8501, a halftone card at ISO 800, the lens
position as ground truth) the card's texture lifts `noise_ref` near focus to 2.3 - 2.9 against 1.15
away from it; the cap engages on those frames (to 2.22, twice the prior sigma) but leaves `es_c50`
and `es_n50` almost unchanged (at most 0.008), so the per-sweep keeper of `p_sharp` is the same as
without the cap (the least-defocused frame in 1 of 3 sweeps) and the pair accuracy within the
sweeps' near-focus window (clear pairs at a blur diameter <= 150 px, `tools/temporal/sweep_eval.py`
of the temporal branch, region box_c) is 0.875 [0.705, 0.989] for version 3 against 0.883
[0.723, 0.990] for version 2. The p that falls
at the sharpest frames there follows the contrast `es_c50 - es_n50`, which turns negative there
(`es_n50` rises faster than `es_c50`: -0.012 / -0.024 before the cap, -0.009 / -0.021 with it); the
cap moves it only slightly (`SHARP_GRAIN_CAP=0` with the version-3 coefficients gives 0.879).

**es_n (coarse-gated steepness).** Per 160 px tile, candidate pixels are those whose coarse-scale
(sigma about 4) structure-tensor coherence is >= 0.7 and whose pre-smoothed local range (on
G(0.75)) is >= 40 grey levels. The top 10 % by G1 gradient magnitude are kept. The tile value is
`sqrt(mean((|grad G0.5|^2 - grain energy of that gradient) / range^2))`, with `grad G0.5` the
central difference of the G(0.5) image. Grain hardly moves the coarse gate or the pre-smoothed
range, and its energy is subtracted from the squared gradient before averaging, so the tile value
has no noise bias. It measures the steepness of the outlines (edges coherent at a coarse scale).

**es_c (fine-gated steepness).** The same range, ranking and value, but the gate is the coherence
of the fine pixel-gradient structure tensor with 0.8 x the expected grain energy removed from its
trace (the factor was chosen label-free on the ladder). It admits edges that are coherent at the
fine scale, i.e. feather detail, which only exists when the focus is right.

**Grid averaging.** `es_n50` / `es_c50` (and the 75th percentiles) are the tile medians averaged
over 16 placements of the 160 px tile grid: every pair of an x shift and a y shift of 0, 40, 80
and 120 px. Until hiso-cover the x and y shifts were equal (4 diagonal grids, still available with
the environment variable `SHARP_TILES=legacy`). For a box under two tiles wide (the 192 px boxes
of small subjects) each grid holds a single tile, clipped to the box and kept when it is longer
than half a tile, so the 4 diagonal grids only ever placed that tile at the top-left or the
bottom-right corner, and a feature in the top-right or bottom-left corner was never at the centre
of a tile. The 16 grids add those placements (hiso-cover, below). With
a single grid the per-frame contrast es_c50 - es_n50 depended on where the tiles fell on the
subject (correlation 0.85 between one grid and the average), and out-of-fold accuracy ranged from
0.667 to 0.771 across grid shifts. Candidates are collected once per 40 px cell and the tiles of
every grid are assembled from cells, so the averaging costs about 1 ms per frame, not 4x (the 16
grids add about 0.2 ms to the 4).

**hf_n / hp_n.** Band-pass and high-pass energies over the box minus the grain's expected energy
in that band. They are computed but not used by the default model (they cost ladder invariance
and did not add accuracy out of fold).

**Default model (`SHARP_MODEL_CONTRAST`).**
`p = sigmoid(b0 + b_es * es_c50 + b_es2 * es_n50 + b_ob * ob_q25)` (with `ob_missing` in place
of the ob term when `ob_q25` is NaN), no ISO term. Current coefficients (16 grids, grain cap;
hiso-cover below): `b0 -0.76648`, `b_es 122.11794`, `b_es2 -127.61960`, `b_ob -0.81939`,
`ob_missing -0.96942`. With `SHARP_TILES=legacy` (4 diagonal grids) the version-3 grain-cap
coefficients are used: `b0 -0.90882`, `b_es 100.68669`, `b_es2 -103.24812`, `b_ob -0.83117`,
`ob_missing -0.98336`; version 2 had `b0 -1.06678`, `b_es 103.02996`, `b_es2 -105.25757`,
`b_ob -0.77780`, `ob_missing -0.92021`. The fit weighs es_c50 and es_n50 almost
exactly oppositely, so it reads their difference: how much steeper the fine coherent detail is
than the outlines. A soft frame has blurred detail and outlines alike; a sharp frame has fine
detail beyond its outlines. Bands: p >= 0.8 `sharp`, >= 0.5 `likely`, >= 0.2 `unsure`, else
`soft`; `noedge` when no tile qualified for es_c and the texture fallback has no valid `tx`
(with a valid `tx`, `p_sharp` is `p_tex` and the band follows from it); `wrongpart` when a sharp/likely region has
`ob_n >= 22` outline points with `ob_med >= 3.0` px. Pass = `sharp` or `likely`.
The coefficients are a ridge logistic fit (ridge 1e-2 on standardised features) to the author's
ratings: `tools/hiso/fit_model.py --cols es_c50,es_n50,ob_q25`.

**Caveat on the specification.** The contrast specification (and the choice of the G0.5
gradient for the value) was chosen after trying about 14 specifications on the same 249 rated
frames. The figures below are out of fold for a fixed specification, but the choice of the
specification was not, so the gain over the legacy model is suggestive, not proven. The grid
averaging was added afterwards for a label-free reason (the feature should not depend on the tile
grid); it lowered the headline LOBO from 0.771 (the luckiest single grid) to 0.743, which is the
more honest figure for new data. The version-3 refit on the capped features (LOBO 0.755) reuses the
same specification; its gain over 0.743 is inside the paired CI ([-0.004, +0.032]).

**Tried and rejected** (same labels, out of fold, and the ladder):

- lower-noise variants of the contrast: log ratio instead of difference, per-tile paired
  difference, shared selection for both gates, fine-only candidate set, mean instead of median
  over tiles, tile sizes 96 / 128 / 224 px, top 20 / 30 / 50 % instead of 10 %, soft coherence
  gates. None reduced the contrast's ladder spread by more than about 10 %; top 20 % was more
  accurate but its logit noisier, so it was not adopted;
- other tile geometries with a single grid (agent C): tiles of 80 / 120 / 240 px, overlapping
  tiles at stride 80 or 60 px: LOBO 0.695 - 0.751, each a single grid and so subject to the same
  grid luck; not adopted;
- `hf_n` as an extra term (+0.012 [-0.019, +0.043] LOBO, costs ladder invariance), `noise_ref`
  or an ISO term (worse out of fold);
- an edge-profile blur width (erf fit across coherent edges, sRGB-linearised): univariate AUC
  0.780 but redundant with es_c50 (Spearman -0.82); as an added term AUC +0.002
  [-0.022, +0.024];
- motion anisotropy (second harmonic of the directional blur): it separates motion blur only
  through the overall blur, and there are only 5 motion bursts.
- grain estimates for boxes without flat blocks, other than the cap (branch hiso-grain): a low
  quantile (2 / 5 / 10 %) of all block energies helps the basket (ISO 50 sigma 3.5 to 1.0) but not
  uniform texture (cutout 4.2 to 2.4, plaster wall 2.9 to 2.5, real grain 0.4); flat blocks from a
  wider region (768 / 1200 px around the box) help only where the texture ends inside it (cutout
  0.2 at 1200 px, wall still 2.5) and a full measurement of the 1200 px crop takes 3x the time; a spectral-shape test
  (gradient / high-pass energy ratio of the flat blocks, 2.4 - 2.5 for grain) separates the woven
  basket (4.3 - 10.6) but not print (cutout F 3.3 - 3.6, its defocused frames 2.7 - 3.4) or
  plaster (2.6 - 2.9); caps tighter than 2 x sigma break the synthetic 25600 rung (above); capping
  the G2-gradient energy too lifts the basket (box384 0.35) but costs 0.004 AUC of the shipped p and
  0.025 ladder agreement at 12800 against main.

## Tile coverage (hiso-cover)

**Problem.** The author reported that small AF boxes seemed to be analysed only in their top-left
corner (R52_6489 / R52_6490: the same 192 px box on the eye, similarly sharp, p 0.36 against 0.05).
The steepness tiles are 160 px, built from 40 px cells anchored at the box corner, and a clipped
tile counts when it is longer than half a tile. The 4 grids used until now shifted x and y by the
same amount, so a 192 px box had exactly one tile per grid, at [0, 160]^2, [0, 120]^2, [80, 192]^2
and [40, 192]^2: only the top-left and bottom-right placements. The fix averages 16 grids, every
pair of x and y offsets (0 / 40 / 80 / 120 px), which adds the top-right and bottom-left
placements. `SHARP_TILES=legacy` (or `0`) restores the 4 diagonal grids and the matching
coefficients, and reproduces the previous output bit for bit (837 frames).

**R52_6489 / R52_6490 is not a layout problem.** In the debug output every tile of R52_6490,
including the tiles that hold the eye, has a contrast es_c - es_n between -0.004 and +0.006, while
R52_6489's tiles range from +0.002 to +0.025. The dark, low-contrast crown of 6490 gives es_c = es_n
wherever the tile sits. With 16 grids the pair scores 0.26 / 0.04 (4 grids: 0.36 / 0.05), and no
layout or aggregation tried below lifts 6490 above 0.16.

**Evaluation** (`tools/cover/cover_eval.py`; every variant with its own refit of
es_c50, es_n50, ob_q25, so layouts are compared at their own calibration; figures on the merged
build with the grain cap and the texture fallback, against `SHARP_TILES=legacy`):

| measure | 4 diagonal grids (legacy) | 16 grids (default) |
|---|---|---|
| box shift +-16 / +-32 px (25 positions, rated frames): logit sd within frame / sd between frames | 0.310 | 0.278 |
| same, boxes <= 240 px / > 240 px | 0.350 / 0.258 | 0.337 / 0.195 |
| same, real2 scenes, box 192 / 384 | 0.294 / 0.130 | 0.273 / 0.105 |
| LOBO accuracy (paired bootstrap CI of the difference) | 0.755 | 0.775 [+0.000, +0.043] |
| LOBO AUC | 0.797 | 0.811 [-0.001, +0.031] |
| 10-fold x 20 accuracy / AUC | 0.750 / 0.797 | 0.770 / 0.812 |
| within-burst pairs (sharp vs not, same burst; 512 pairs, 18 bursts): p ranks right | 0.838 | 0.848 [-0.008, +0.031] |
| ladder, shipped band, pass agreement 3200 / 6400 / 12800 / 25600 | 0.969 / 0.956 / 0.956 / 0.906 | 0.981 / 0.950 / 0.937 / 0.881 |
| ladder, shipped band, 4-band agreement | 0.918 / 0.893 / 0.855 / 0.742 | 0.925 / 0.893 / 0.843 / 0.704 |
| real1 series A (box 384) p at ISO <= 1600 / >= 3200; A vs B-D AUC | 0.742 / 0.566; 1.00 | 0.868 / 0.715; 1.00 |
| real2 box 384: F vs O AUC per scene, ISO <= 12800 | 1.00 everywhere | 1.00 everywhere |
| real2 box 192 cutout: F vs O AUC ISO <= 1600 / 3200 - 12800 | 0.42 / 1.00 | 0.33 / 0.67 |
| steepness stage, AVX-512 (3 alternating runs, pinned) | 1.52 - 1.58 ms | 1.65 - 1.79 ms |

The label-free gain is the shift stability: the logit moves 10 % less when the box moves, 24 %
less for boxes over 240 px, but only 4 % less for the small boxes of the report. The accuracy
gains are within noise (the CIs touch 0). The costs: 3 - 4 more flips of 159 on the 12800 and
25600 ladder rungs, and the 192 px box of the printed cutout scene, which was already failing.
Its texture inflates the grain estimate, so the in-focus contrast is about 0 or negative (-0.008 to
+0.002 with 16 grids): all six in-focus frames at ISO <= 1600 score p 0.02 - 0.05. With 4 grids
four of them score 0.01 - 0.04 and two (ISO 800 / 1600) 0.42 / 0.23, where the two diagonal
placements happened to catch detail with a positive contrast; the 16-grid average dilutes it. AVX-512, AVX2 and scalar give identical
es_c50 / es_n50 and bands on the 837 frames.

**Tried and rejected** (measured before the grain cap, at 3df205a, against its 4-grid baseline:
shift ratio 0.312, LOBO AUC 0.795, within-burst p 0.848; each with its own refit; the switches are
in commit 332d2fd, `SHARP_TILES="layout,tile_min,q50,cand_scale"`):

- anchored edge tiles (a clipped tile at the far edge moved back inside the box so it is always
  full size): shift ratio 0.300, LOBO AUC 0.784, within-burst p 0.807 [-0.087, -0.004];
- anchored tiles with independent x / y offsets: 0.287, AUC 0.791, within-burst 0.811;
- tiles scaled to the box (half the box, at least 80 px), with and without scaled candidate
  minimums: 0.406 / 0.494, AUC 0.775 / 0.812, within-burst 0.771; 120 px scaled: 0.343, AUC 0.791
  (smaller tiles hold too few candidates and are noisier);
- one whole-box tile for boxes under 1.5 tiles: 0.330, AUC 0.775;
- four corner tiles for boxes under 2 tiles (median / mean): 0.292 / 0.264, AUC 0.762 / 0.759;
- 75th percentile or maximum over tiles instead of the median (with anchored tiles): 0.305 /
  0.259, AUC 0.744 [-0.109, -0.002] / 0.680; 75th percentile with 80 px tiles: 0.369, AUC 0.737;
- mean over tiles instead of the median: with the 4 grids 0.292, AUC 0.794 but LOBO accuracy
  0.715; with the 16 grids 0.270, AUC 0.812, contrast within-burst 0.896 [+0.010, +0.069] against
  0.854 but no better on p, so the median was kept.

## Texture measure (hiso-tex)

The edge features need coherent steep edges. A box of fine texture without strong edges (plaster,
bark, fur seen flat, foliage at a distance) qualifies no edge tile: the band is `noedge` and
`p_sharp` is NaN. On the in-focus / out-of-focus series of the author's ("real2": wall, basket,
cutout, cat; F and O at each ISO 50 - 51200) the library returns NaN on all 22 wall frames.

**Method.** Two band-passes over the box: b2 = G1(Y) - G2(Y) at full resolution (about
0.07 - 0.15 cycles/px) and b3 = G1(Yb) - G2(Yb) on the 2x2-binned image (half that frequency).
Defocus removes the finer band before the coarser one, so the ratio of their texture energies is
a spectral slope that falls with defocus and does not depend on the texture's contrast.

- Energy E_b = mean b^2 over the box; E0 likewise for the finest band b0 = Y - G0.5.
- Grain G_b = mean over the box's pixels of min(1.25 k_b nlf2(grey), prior_b(ISO, grey)). k_b is the
  frame's own estimate (median NLF-normalised variance of b over the flattest quarter of the 16 px
  blocks, the library's noise blocks); the factor 1.25 corrects its low bias (the lowest-range
  selection reads pure grain 10 - 25 % low). The prior (`src/tex_prior.h`) is the grain variance
  by ISO (50 - 51200, log-linear in between), band and grey level (16 bins, linear in between),
  measured on whole NR-off defocused frames of the real ISO ladder (series B, C, D). The min makes
  texture in the flat blocks harmless (the prior caps it) and a quieter frame than the prior
  count as quieter. Without an ISO (iso <= 0) only the frame's estimate is used, without the 1.25.
- Self-check s = clamp(E0 / G0, 1, 2): b0 holds little texture once the focus is off, so when it
  holds more energy than the grain predicts, the grain of b2 and b3 is scaled up by s (a prior
  that is too low: another body, a hot sensor). On sharp frames s reaches 2 and over-reads the
  grain, which is small against the texture there.
- T_b = E_b - 1.1 s G_b; `tx_ok` = T3 > 0 and T3 >= 0.25 s G3; `tx` = max(T2, 0) / T3;
  `p_tex` = sigmoid(4 ln(tx / 0.22)).
- The kernels produce the ISO-free sums (E2, E0 in the hf loop; k2, k0 in the noise blocks; b3,
  its energy, k3 and the box's grey histogram in the coarse stage); the ISO-dependent part runs in
  scalar code in `sharp.cpp`, so all paths give the same result (max |d tx| 3e-7 between paths on
  real2). The Python reference `tools/tex/texlib.py` agrees with the library to max |d tx| 0.0011
  on the real2 crops (`tools/tex/cmp_cpp.py`).

**real2, F vs O AUC of tx** (box only; n per ISO bin 6 v 6 / 3 v 3 / 2 v 2 frames; bins
<= 1600 / 3200 - 12800 / >= 25600; the labels are the series' own F / O):

| scene | box 192 | box 384 |
|---|---|---|
| wall | 1.00 / 1.00 / 0.50 | 1.00 / 1.00 / 0.75 |
| basket | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| cutout | 1.00 / 1.00 / 0.25 | 1.00 / 1.00 / 0.75 |
| cat | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |

Pooled over the four scenes at ISO <= 12800 the AUC is 1.00 at both box sizes: F min 0.276 /
0.261, O max 0.151 / 0.185 (box 192 / 384), hence the threshold 0.22. Wall, box 384, by ISO:
F 1.66 - 1.80 at 50 - 400, 1.50 - 1.54 at 800, 1.11 at 1600, 0.83 at 3200, 0.46 at 6400,
0.29 - 0.33 at 12800, invalid or 0 at 25600 and 51200; O 0.07 - 0.10 at 50 - 100, 0.00 - 0.02
at 200 - 3200, invalid from 6400. It stops separating at ISO 25600, where the wall's texture
is below the grain. With the fallback the 22 wall frames get bands: F 17 sharp, 1 likely, 1 soft,
3 noedge (invalid); O 14 soft, 8 noedge.

Agreement with the edge features where both exist (Spearman of tx with es_c50 - es_n50 on real2):
cat 0.83, basket 0.84 / 0.79, cutout 0.15 / 0.90 (box 192 / 384); on the 249 rated frames 0.55.

**Grain does not create sharpness.** On the real2 O frames tx stays flat or falls with ISO
(basket O 0.11 at ISO 50, 0.06 at 400 - 3200, 0.00 from 12800). On the synthetic ladder
(`tools/ladder/`, rungs 3200 - 25600 on the ISO 100 real2 frames, 3 seeds) the O frames of all
scenes stay flat or fall at every rung; F frames lose some (wall F 1.73 at ISO 100, 0.83 at the
12800 rung, invalid at 25600; cutout F 0.74 to 0.59). Without the self-check, the 25600 rung
(whose synthetic grain is 13 - 44 % above the prior) raised basket O from 0.12 to 0.29 - 0.52;
the self-check brings it to 0.

**Rated frames** (the author's ratings, 249 frames, 91 sharp, 53 bursts). Only 2 have no edge
features (R52_5238, R52_5242, both "nobird", ISO 1250); tx is invalid on both, so they stay
`noedge`. tx is valid on 247. Univariate AUC of tx 0.702 against 0.827 for p_sharp; median tx
sharp 0.375, slight 0.266, soft 0.20. On the whole 837-frame manifest 28 frames are `noedge`,
26 unrated plus those 2; the fallback bands 3 of them (R52_6184 likely, R52_6193 soft, R52_6741
sharp, all unrated), the rest have no texture above the grain.

**Integration.** As a fallback only: when no edge tile qualified (`noedge`) and `tx_ok`, the
default model's `p_sharp` is `p_tex` and the band follows from it (on by default; `SHARP_TEX=0`
turns it off; the fields are filled either way). The fallback does not enter the model fit, and
every frame with edge features gets exactly the same features, `p_sharp` and band as without it
(checked on the 249 rated frames). In the merged version 3 the fallback bands the 22 real2 wall
frames as above; on the full manifest it changes no rated frame. As an extra term of the default
model it was not adopted (hiso-tex branch, version-2 features): paired LOBO OOF AUC +0.001 [-0.021, +0.023] against 0.795, LOBO accuracy 0.751 against 0.743
(difference [-0.011, +0.031]); no loss, no proven gain. Earlier variants showed up to +0.030
[-0.001, +0.075] but moved with details such as the ISO interpolation of the prior (+0.023 with
the nearest table ISO, +0.013 with log-linear), so the term is fragile.

**Cost.** +0.23 ms/frame on AVX-512 (5.48 to 5.71 ms/frame mean over the 453 bench crops,
single thread, `taskset -c 2`, `tools/hiso/bench_crops.py -k 3`), mostly the extra G1 blur of the
binned image in the coarse stage (+0.20); AVX2 6.20 to 6.50, scalar 18.13 to 18.86.

**Tried and rejected:**

- kurtosis of the band-passes (b0 - b3, high-pass) as a grain-independent detail measure: pooled
  F vs O AUC at ISO <= 12800 0.42 - 0.67, reversed on the wall (0.19 - 0.30 for the fine bands),
  and on the wall O frames it moves with ISO (b0: 4.4 at 50, 7.1 at 800, 3.7 at 51200);
- other band pairs: b1 / b3 (b1 = G0.5 - G1): basket at ISO 3200 - 12800 0.44 - 0.89, pooled
  0.91 - 0.99; b1 / b2: pooled 0.70 - 0.82. b1 sits where the grain and the JPEG quantisation
  are strongest;
- the frame's own grain estimate alone (c = 1): wall O tx rises with ISO (0.19 at 50, 1.00 at
  3200, 0.89 at 51200), false sharpness from grain, because the lowest-range blocks read the grain
  low; with the self-check it over-subtracts and the wall becomes invalid from ISO 400;
- the prior alone: identical to the min on real2 (the camera matches its own prior); the min is
  kept so a quieter frame (another body, a cooler sensor) is not over-subtracted;
- fine-band energy above the grain as an absolute measure (T_b, without the ratio): on real2 it
  separates as well (pooled AUC at ISO <= 12800 0.99 - 1.00 for b1, 0.96 for b2), but real2 has
  only four textures, and the energy scales with the texture's contrast, so a contrasty defocused
  texture would read sharper than a faint sharp one; the ratio is contrast-free by construction.
  The excess ratio E / G - 1 was weaker (0.77 - 0.91);
- tx as an extra term of the default model (above).

## Accuracy

Ground truth is the author's own ratings only (249 rated single-box `testsel` frames in 53
bursts, 91 rated `sharp`; the blind-rater columns in Magpie are Claude agents and were not used).
Pass/fail: band `sharp` or `likely` against the rating `sharp`. Out-of-fold (OOF) figures are
leave-one-burst-out (LOBO) with the specification refitted in each fold (pass = p >= 0.5);
10-fold x 20 grouped by burst gives 0.750 for the default (LOBO 0.755). CIs are cluster
bootstraps over bursts. All figures in this section are version 3 (grain cap, refitted
coefficients, texture fallback) with the 4 diagonal tile grids, i.e. `SHARP_TILES=legacy`; version
2's are given for comparison. The default now averages 16 grids: LOBO 0.775 [0.728, 0.824],
10-fold x 20 0.770, OOF AUC 0.810 (paired figures and ladder in "Tile coverage (hiso-cover)").

Version 3 against version 2 (main 3df205a), paired over the same frames, burst bootstrap:

| check | version 2 | version 3 |
|---|---|---|
| full set, AUC of the shipped p (NaN as 0) | 0.827 | 0.829 [-0.006, +0.013] |
| full set, pass accuracy of the shipped band | 0.763 | 0.775 [+0.000, +0.030] |
| full set, refitted OOF AUC | 0.795 | 0.797 [-0.008, +0.017] |
| full set, LOBO accuracy | 0.743 | 0.755 [-0.004, +0.032] |
| synthetic ladder, shipped-band pass agreement 3200 / 6400 / 12800 / 25600 | 0.975 / 0.969 / 0.962 / 0.899 | 0.969 / 0.956 / 0.956 / 0.906 |
| real2 box384, sharp (F) p mean / min at ISO <= 1600: cutout / basket / cat | 0.45 / 0.39, 0.26 / 0.18, 0.74 / 0.51 | 0.71 / 0.61, 0.29 / 0.21, 0.74 / 0.51 |
| real2 box384, wall F p mean / min at ISO <= 1600; O p max, all ISO | NaN (noedge) | 1.00 / 1.00; 0.04 |
| real2 box384, F vs O AUC per scene, ISO <= 1600 / 3200 - 12800 | 1.00 / 1.00 (wall: none) | 1.00 / 1.00 (wall included) |
| real2 box192, F p mean at ISO <= 1600: basket / cutout; cutout F vs O AUC | 0.37 / 0.13; 1.00 | 0.26 / 0.12; 0.42 |
| real1 box384, series A p at <= 1600 / >= 3200; A vs B/C/D AUC | 0.745 / 0.567; 1.000 | 0.742 / 0.566; 1.000 |
| real1 box192, series A p at <= 1600 / >= 3200; B/C/D max p | 0.694 / 0.457; 0.138 | 0.692 / 0.454; 0.143 |

The grain cap changes the features of 28 of the 837 manifest frames (14 rated); the texture
fallback changes no rated frame. With version 2's coefficients on the capped features the first
two rows are the same (0.829 [-0.005, +0.013], 0.775), so the gain there is the cap's, not the
refit's. The box192 cutout loss is the single-tile noise described under "Grain cap" (its F and O
frames all fail there in both versions). `iso_table.py` below drops NaN p instead of scoring it 0,
hence its AUC 0.827 against 0.825 for version 2.

### Per-ISO table (full 837-frame manifest)

`tools/hiso/iso_table.py --box feat.csv` (836 of the 837 frames measured; one returns an error).
Cells are accuracy / AUC / balanced accuracy unless stated.

| row | ISO < 1600 | 1600 - 6400 | 6400 - 12800 | >= 12800 | all |
|---|---|---|---|---|---|
| all frames: n / pass share (no labels) | 159 / 0.409 | 384 / 0.302 | 224 / 0.268 | 69 / 0.101 | 836 / 0.297 |
| rated: n / share sharp | 35 / 0.257 | 115 / 0.330 | 82 / 0.451 | 17 / 0.412 | 249 / 0.365 |
| all-fail classifier accuracy | 0.743 | 0.670 | 0.549 | 0.588 | 0.635 |
| default model, OOF | 0.857 / 0.902 / 0.795 | 0.765 / 0.778 / 0.711 | 0.720 / 0.802 / 0.708 | 0.647 / 0.643 / 0.593 | 0.755 [0.705, 0.808] / 0.796 / 0.714 |
| version 2 default model, OOF | 0.829 / 0.898 / 0.739 | 0.748 / 0.778 / 0.698 | 0.720 / 0.805 / 0.708 | 0.647 / 0.643 / 0.593 | 0.743 [0.694, 0.794] / 0.794 / 0.702 |
| legacy spec (es_q75, hf_snr, hp_snr, ob_q25, ISO), OOF | 0.829 / 0.795 / 0.703 | 0.687 / 0.723 / 0.620 | 0.659 / 0.774 / 0.646 | 0.588 / 0.671 / 0.586 | 0.691 [0.606, 0.774] / 0.749 / 0.644 |
| shipped default, in sample | 0.914 / 0.912 / 0.870 | 0.765 / 0.824 / 0.691 | 0.756 / 0.823 / 0.747 | 0.647 / 0.643 / 0.593 | 0.775 / 0.827 / 0.730 |
| version 2 shipped default, in sample | 0.857 / 0.907 / 0.759 | 0.757 / 0.827 / 0.685 | 0.756 / 0.827 / 0.747 | 0.647 / 0.643 / 0.593 | 0.763 / 0.825 / 0.715 |

ISO >= 6400 out of fold (version 2): default 0.707 [0.620, 0.771], legacy spec 0.646. Paired OOF AUC
differences for the same specification: G0.5-gradient value against the earlier pixel-gradient
value +0.012 [+0.002, +0.025] (single grid); grid-averaged against single grid -0.006
[-0.064, +0.051]. Single grids shifted by 0 / 40 / 80 / 120 px scored LOBO 0.771 / 0.743 / 0.719 /
0.667 (AUC 0.801 / 0.767 / 0.786 / 0.701).

Reading the table:

- Read accuracy against the base rate. The all-fail classifier scores 0.743 below ISO 1600, so
  0.83 there is a modest gain; AUC and balanced accuracy are the fairer measures.
- ISO >= 12800 is weak: 17 labels in 8 bursts, AUC 0.64, balanced accuracy 0.59. The library
  passes only 10 % of the 69 frames in that bin (0.27 - 0.41 below). The 7 rated-sharp frames
  there have a contrast (es_c50 - es_n50) of 0.018 median, against 0.024 - 0.027 for sharp frames
  at lower ISO. The synthetic ladder shows no such drift, so the likely cause is in-camera noise
  reduction removing fine detail (which the ladder does not model) or the scenes; the labels
  cannot separate the two. Adding `noise_ref` or an ISO term to the model makes it worse out of
  fold (LOBO 0.763 / 0.759, >= 12800 accuracy 0.47 / 0.53), so neither is used.
- Per-ISO medians of any feature are dominated by the scenes in each bin, not by ISO.
- The most noise-invariant model (es_n50 + ob_q25 alone, ladder pass agreement >= 0.975 on every
  rung) scores LOBO 0.594 [0.482, 0.686], AUC 0.670. The contrast carries the accuracy and also
  most of the noise; with these features that trade-off is fundamental (see the ladder).

### Noise ladder (label-free)

`tools/ladder/`: the 159 clean low-ISO frames (ISO < 1600) are re-rendered at ISO 3200, 6400,
12800 and 25600 by adding synthetic grain with the camera's own measured noise power spectrum
and sigma(brightness) at that ISO (minus the frame's own noise), then re-encoding with the
camera's luma quantisation table. The rungs differ only by the grain, so any change of feature or
band is noise sensitivity. `ladder_eval.py` reports the library's shipped band;
`ladder_models.py` refits a specification on the rated frames (pass = p >= 0.5). Version 3 loses
one or two frames per rung at 3200 - 12800 against version 2: textured frames that the grain cap
lets pass on the clean rung (the clean pass rate rises from 0.396 to 0.409) fall back at the noisy
rungs, where the synthetic grain brings the measurement under the cap again ("Grain cap"). The rows
for the single grid, the legacy specification and es_n50 + ob_q25 are version 2 figures.

| rung | 3200 | 6400 | 12800 | 25600 |
|---|---|---|---|---|
| default, shipped band: 4-band agreement with clean | 0.918 | 0.893 | 0.855 | 0.742 |
| default, shipped band: pass agreement | 0.969 | 0.956 | 0.956 | 0.906 |
| default: flips pass-to-fail / fail-to-pass | 5 / 0 | 6 / 1 | 6 / 1 | 8 / 7 |
| default: pass rate (clean 0.409) | 0.377 | 0.377 | 0.377 | 0.403 |
| default: p_sharp change, median / half-IQR | -0.001 / 0.014 | +0.001 / 0.025 | -0.002 / 0.035 | +0.010 / 0.057 |
| 16 grids (hiso-cover default): 4-band / pass agreement | 0.925 / 0.981 | 0.893 / 0.950 | 0.843 / 0.937 | 0.704 / 0.881 |
| 16 grids: flips pass-to-fail / fail-to-pass; pass rate (clean 0.409) | 3 / 0; 0.390 | 5 / 3; 0.396 | 6 / 4; 0.396 | 11 / 8; 0.390 |
| version 2 default: 4-band / pass agreement | 0.937 / 0.975 | 0.912 / 0.969 | 0.868 / 0.962 | 0.736 / 0.899 |
| version 2 default: flips pass-to-fail / fail-to-pass; pass rate (clean 0.396) | 4 / 0; 0.371 | 4 / 1; 0.377 | 4 / 2; 0.384 | 7 / 9; 0.409 |
| default, single grid (before averaging): pass / 4-band agreement | 0.981 / 0.925 | 0.969 / 0.874 | 0.931 / 0.780 | 0.937 / 0.767 |
| legacy spec: pass agreement | 0.937 | 0.893 | 0.849 | 0.742 |
| legacy spec: flips pass-to-fail / fail-to-pass | 0 / 10 | 5 / 12 | 4 / 20 | 3 / 38 |
| legacy spec: pass rate (clean 0.409) | 0.472 | 0.453 | 0.509 | 0.629 |
| es_n50 + ob_q25 only: pass agreement | 0.994 | 1.000 | 0.981 | 0.975 |

Feature change against clean (median / half-IQR, rungs 3200 / 6400 / 12800 / 25600):
`es_n50` median -0.001 to 0.000, half-IQR 0.001 / 0.002 / 0.006 / 0.011; `es_c50` median
0.000 to +0.004, half-IQR 0.001 / 0.004 / 0.006 / 0.011; legacy `es_q75` median +0.001 / +0.009 /
+0.017 / +0.027; `noise_sigma` +0.28 to +5.6 grey levels; `hf_snr` -0.22 to -1.21. The default
model's errors on the ladder are nearly symmetric (its pass rate stays at 0.37 - 0.41); the legacy
model's are one-sided (it passes more noisy frames). Grid averaging made the default steadier up
to ISO 12800 (refit-model logit spread 0.101 / 0.227 / 0.307 against 0.124 / 0.288 / 0.418 with
one grid) and about the same at 25600 (0.517 against 0.533); the 25600 rung is extrapolated from
the 12800 noise spectrum, and its 16 flips of 159 are within the rung's noise.

Pass agreement (the frame kept pass or fail) and 4-band agreement (it kept its exact band) are
different measures. On the same build the previous default scored 0.937 / 0.925 / 0.925 pass
agreement and 0.836 / 0.761 / 0.774 band agreement at 6400 / 12800 / 25600, which is why earlier
reports quoted 0.92 - 0.95 and 0.76 - 0.84 for the same model.

### fa4b with library features swapped in (`tools/hiso/fa4_swap_n.py`)

This is what the Magpie viewer would compute after integration: Magpie's own `focus_abs.classify`
(fa4b, with the detector's subject features unchanged) fed with library features. fa4b was
fitted on these labels, so every row is in sample for fa4b.

| configuration | all rated (249) | ISO >= 6400 (99) |
|---|---|---|
| fa4b with its own features | 0.819 | 0.798 |
| legacy library features (`es_q75`, `tiles`, `1.5 * hf_snr + 0.75`, `ob_med`, `ob_n`) | 0.827 [0.772, 0.872] | 0.808 |
| `es_c75` mapped as `fa_tile75` (affine fit on the ISO < 1600 frames) | 0.787 | 0.747 |
| fa4b box probability replaced by the library's `p_sharp` | 0.787 [0.724, 0.836] | 0.707 |

All rows are inside each other's confidence intervals. The legacy library features reproduce
fa4b. The new box model does not improve fa4b, whose accuracy comes mostly from the detector
stage (the `wrongpart` and `slight` ratings need the subject box). The library's default model
works on the box alone, without the detector.

### Equivalence of the version-1 features with fa4 (all 837 frames)

| fa4 feature | library feature | Pearson | Spearman |
|---|---|---|---|
| `fa_tile75` | `es_q75` | 0.998 | 0.998 |
| `fa_ob` | `ob_med` | 0.994 | 0.988 |
| `fa_sn` | `noise_sigma` | 0.869 | 0.930 |
| `fa_hf` | `hf_snr` | 0.444 (0.68 without one outlier) | 0.779 |
| `fa_obn` | `ob_n` | - | 0.996 (`ob_n >= 22` reproduces `fa_obn >= 50` on 100 % of frames) |

`hf_snr` is a difference of Gaussians over the box, not fa4's FFT band over Hann tiles; it ranks
frames the same way, and `fa_hf ~ 1.5 * hf_snr + 0.75` gives the closest band agreement.

## Speed

Version 3 against version 2 (main 3df205a), `tools/hiso/bench_crops.py` on the 453 crops below,
pinned to one core (`taskset -c 2`) under `flock`, runs in ABBA order, load average 1.6 - 7.9:

| path | version 2, ms/frame (two runs) | version 3 | difference |
|---|---|---|---|
| AVX-512 (k = 8) | 5.14 / 5.15 | 5.38 / 5.40 | +0.25 |
| AVX2 (k = 5) | 5.98 / 5.97 | 6.33 / 6.29 | +0.34 |
| scalar (k = 3) | 17.87 / 17.86 | 17.90 / 17.45 | none measurable |

The added time is the texture measure (coarse stage +0.18 on AVX-512 and +0.19 on AVX2 for the extra
G1 blur of the binned image, noise blocks +0.09 / +0.10 for the per-block band variances); the grain
cap costs nothing measurable. Earlier rounds taken while other jobs loaded the machine (load 4 - 31)
scattered by +-2 ms per run and are not used. The tables below are version 2 figures.

Measurement only (JPEG decode excluded), on 453 pre-decoded box crops of the evaluation set
(mean box 0.44 Mpx), `tools/hiso/bench_crops.py -k 3` under `flock` pinned to one core
(`taskset -c 2`), per-frame minimum of the passes, Zen 5 laptop on AC power. Measured by agent B2
at the final kernels (554d5b1 + 507336e, same code as this branch) interleaved with the 7d4f0c6
base in one session, load average 4.4-4.7 (the SMT sibling of the pinned core was partly busy):

| path | measure ms/frame (mean) | median | p90 | 7d4f0c6 mean, same session |
|---|---|---|---|---|
| AVX-512 | 5.58 | 1.67 | 16.05 | 7.04 |
| AVX2 | 6.25 | 1.81 | 17.85 | 8.24 |
| scalar | 19.38 | 7.50 | 55.18 | 19.76 |

A quieter single run (load 1.5) gave AVX-512 5.45 and AVX2 6.10 ms/frame.

Per-stage split (ms/frame, same session):

| stage | AVX-512 | AVX2 | scalar |
|---|---|---|---|
| binning + local range | 0.17 | 0.18 | 0.50 |
| pre-smoothed range | 0.28 | 0.30 | 1.00 |
| full-res blurs (G1, G0.5, G2), one streaming pass | 0.94 | 1.06 | 5.64 |
| noise blocks (NLF) | 0.57 | 0.66 | 1.61 |
| gradients + fine tensor | 0.55 | 0.60 | 2.11 |
| coarse scale | 0.55 | 0.59 | 2.63 |
| steepness (es, es_n, es_c; cells, 4 grid offsets; the 16 grids of hiso-cover add about 0.2) | 1.48 | 1.83 | 3.73 |
| band energies | 0.35 | 0.36 | 0.58 |
| outline blur | 0.74 | 0.75 | 1.77 |

The time scales with the box area (large boxes pull the mean up, hence median << mean). Version 1
measured 5.01 ms/frame (AVX-512) on the same crops; the noise-robust features and the grid
averaging cost about 2 ms, which the kernel work of 69551e0 / 554d5b1 won back for the most part.
AVX2 is within about 12 % of AVX-512 (the kernels are mostly memory-bound). The scalar path keeps
the separable local range (507336e), which is faster without vectors; its figure moved little.
`-march=znver4/znver5` and FMA contraction gave no measurable gain, so the generic AVX-512 flags
stay.

End to end (locate and read the JPEG from the CR3, decode the box's luma, measure; `sharp_cli`,
AVX-512, the 453 frames), measured by B2 at 554d5b1:

| | 7d4f0c6 | 554d5b1 (final kernels) |
|---|---|---|
| 1 thread (`taskset -c 2`), best wall ms/frame, two runs, load 3.3-9.6 | 18.05 / 20.99 | 17.61 / 18.63 |
| of which measure (thread time) | 7.54 / 8.46 | 6.02 / 6.30 |
| 16 threads (`--threads 0`), best wall ms/frame, two runs | 4.37 / 4.38 | 3.37 / 3.39 |
| 16 threads, frames/s | 229 | 296 |

A standalone run at load 1.5 gave 16.44 ms/frame on one core (measure 5.66) and 3.35 ms/frame
(about 300 frames/s) with 16 threads. On one core the JPEG crop decode is now the largest cost,
10-12 ms per frame in these loaded runs; B2 measured 6.2 ms against 15.5 ms for turbojpeg's
cropped decode on a quieter machine (d0ef181). With turbojpeg the end-to-end figures were about
32 and 5.0 ms/frame (23d5c6e). For comparison, Magpie's Python `focus_abs.measure` box pass takes
about 183 ms per frame for the measurement alone.

## Tests

`./build/sharp_test` (or `ctest`) runs:

- cross-ISA: a synthetic scene at three noise levels measured on every available path; tile
  counts within 1 (ties at the top-10 % threshold), noise estimates, SNRs and the steepness
  features (including `es_c50` / `es_c75`) within tolerance of the scalar path;
- noise robustness: the scene with added grain of several sigmas; `es_n50` and `es_c50` must move
  by less than 5 %, the contrast `es_c50 - es_n50` by less than 0.006, `hf_n` by less than
  `hf_snr`, and `p_sharp` by less than 0.10;
- box placement: the box moved by 20 and 40 px (half and one grid step) over the same scene;
  `es_c50` must change by less than 3 % relative, `es_n50` by less than 5 %, `tiles_c` by at most 1
  (60 and 100 px shifts are printed only, since they also change the content inside the box);
- models: the default kind is `SHARP_MODEL_CONTRAST` with `b_es > 0` and `b_es2 < 0`, the p
  formula matches `sharp_classify`, the default p does not depend on ISO, and the legacy formula
  holds;
- blur series: Gaussian blur sigma 0.6 - 4 with and without noise; `es_q75` must fall, `ob_med`
  must rise, `hf_snr` must fall when noise is present;
- texture measure: a synthetic texture without strong edges (no edge tile) with flat squares;
  sharp `tx` > 0.5 and band `sharp` through the noedge fallback, defocused (sigma 3) `tx` < 0.15
  and band `soft`; added grain (sd 1.5, 3) keeps the sharp texture above 0.3 and does not raise
  the defocused one; ISO 3200 (prior) keeps the sharp texture valid; paths agree within 1e-3; a
  flat box gives `tx_ok` 0;
- API edge cases: box too small, box partly outside, box larger than the cap, row stride,
  invalid ISA, flat image (0 tiles, `noedge`).

`./build/debug_test` (ctest `debug_test`) checks the debug API on every available ISA path:

- the debug call's features equal the normal call's bit for bit (all fields except `ms`), for u8
  and f32 input, on synthetic scenes (clean, noisy and grainy, portrait, a box at the image edge, a
  small box, a box over the 1200 px cap, a flat image, a grainy scene at ISO 400 where the grain
  cap applies, and a texture without edges at ISO 1600 and without an ISO);
- the buffers explain the features: the per-grid medians are the medians of the listed tiles and
  `es_c50` / `es_n50` their means, and the diagonal grids equal the per-offset fields; the tile
  counts match; the selected pixels in `edge_c` / `edge_n`
  add up to the top-10 % counts of the qualifying tiles; `noise_sigma` is the median sigma of the
  used blocks / 0.62; `ob_cand`, `ob_n`, `ob_q25` and `ob_med` follow from the points; the terms add
  up to `z` and `p = 1 / (1 + exp(-z))`; the crop is the input region;
- the grain cap: `grain_energy` is `min(grain_measured, grain_limit)` per operator and the G2 limit
  is NaN; the texture measure: `tx` and `tx_ok` follow from `tex_energy`, `tex_grain` and `tx_s`
  (within 1e-3); when `tex_fallback` is set, `p_sharp` equals `p_tex` and `z` is NaN;
- error returns leave no buffers, and repeated calls release everything.

With `-DSHARP_TEST_MANIFEST=frames.csv` (columns `path`, `af_box`, `iso`; needs turbojpeg) ctest also runs
`debug_test_real`, which measures every 120th frame of the manifest the same way (`SHARP_TEST_EVERY` changes
the step). On the 837-frame manifest with every 8th frame (105 frames, 3 ISA paths, u8 and f32) all checks pass,
and at version 3 they pass on all 837 frames (`SHARP_TEST_EVERY=1`, 71 million checks). The ctest suite passes
under AddressSanitizer and UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`, leak check on).

On the 837 real frames at c51ed3e and again at 507336e (AVX-512, AVX2 and scalar), `es_*`,
`es_n*`, `es_c*`, the tile counts and the bands are identical on every frame. At version 3 the
same holds, and `tx`, `p_tex` and `p_sharp` agree within 1e-5 between the paths (the same spread
as version 2's `p_sharp`, 1e-6 - 1e-5). With `SHARP_GRAIN_CAP=0 SHARP_TEX=0` and version 2's
coefficients, version 3 returns version 2's `sharp_features` fields bit for bit on all 836
measurable manifest frames.

## Reproducing the figures

With `$MAGPIE_DATA/sharplib_work` the work directory holding `frames.csv` (the manifest from `tools/make_manifest.py`) and
the ladder:

```
./build/sharp_cli --isa avx512 --threads 8 --out feat.csv $MAGPIE_DATA/sharplib_work/frames.csv
python tools/hiso/iso_table.py --box feat.csv                                      # per-ISO table
python tools/hiso/eval_b.py --box feat.csv --spec 'default:es_c50,es_n50,ob_q25'   # OOF, kf20, per bin
python tools/hiso/fit_model.py --box feat.csv --cols es_c50,es_n50,ob_q25          # model_default() coefficients
SHARP_LIB=build/libsharp.so python tools/ladder/ladder_eval.py --ladder $MAGPIE_DATA/sharplib_work/hiso/A/ladder/ladder.csv --out ladder_feat.csv
python tools/ladder/ladder_models.py --feat feat.csv --ladder-feat ladder_feat.csv --spec 'default:es_c50,es_n50,ob_q25'
SHARP_LIB=build/libsharp.so python tools/hiso/fa4_swap_n.py                       # needs the Magpie repo
flock $MAGPIE_DATA/sharplib_work/hiso/bench.lock taskset -c 2 python tools/hiso/bench_crops.py -k 3        # timings
```

The ladder itself is built with `tools/ladder/noise_model.py` and then
`tools/ladder/make_ladder.py` (see their docstrings). The Python tools need numpy, pandas and
Pillow only (no scipy, no sklearn).

## Subject finder (`sharp_subject_rgb`)

A CPU alternative to Magpie's YOLO subject mask: given an RGB region around the AF box, it grows a mask
over the subject the box sits on and returns it with a confidence (0 = no subject). It is independent of
the sharpness features, and nothing in Magpie calls it yet; the viewer still uses YOLO.

Method (src/subject.cpp):

- The region is area-averaged to a Lab grid with a 160 px long side.
- A background GMM is fitted on the region's border ring. The box core is split into 3 colour
  clusters, and the seed is the one that is most present in the core and least like the ring.
- GrabCut runs for 3 rounds (GMM unaries, 8-way contrast pairwise terms, BK min-cut, hard-EM refit).
  The seeded component is kept and holes are filled. When the result is not object-like, a second cut
  is seeded from the most salient blob near the box (for example a bird beside a box on the sky).
- An appendage cut removes thin attachments that reach the region border (perches, branches, posts)
  and keeps short ones (legs, bill, tail). It also keeps thick parts cut apart by an occluder.
- A stuff rule returns conf 0 when the mask is a speck or when its colour model explains much of the
  area outside the mask (foliage, bark, grass).
- The boundary band is cut again at region resolution.

Speed: about 27 ms per frame on one Zen 5 thread (median; p95 75 ms).

Accuracy on Magpie's 249 rated test frames (tools/subject/eval.py; the masks feed Magpie's subject features
and the 'fa4 + legacy p, contrast band' model, leave-one-burst-out):

| mask source | accuracy [95 % CI] | vs YOLO, paired | wrongpart caught | sharp kept |
|---|---|---|---|---|
| YOLO11m-seg (GPU), same region grid | 0.819 [0.749, 0.871] | | 0.836 | 0.769 |
| this finder | 0.783 [0.713, 0.841] | -0.036 [-0.090, +0.024] | 0.787 | 0.714 |
| no subject (box only) | 0.771 | | | |

The finder was built from four competing prototypes, each on its own branch:

| branch | idea | accuracy | ms |
|---|---|---|---|
| `subj-grabcut` | GrabCut-lite, the base of main | 0.771 | 25 |
| `subj-crawl` | adaptive colour region-growing crawler | 0.767 / 0.743 | 50-65 |
| `subj-geodesic` | geodesic seed competition | 0.727 | 45 |
| `subj-slic` | SLIC superpixels plus region merging | 0.707 | 21 |

`subj-merge2` (now main) added crawl's appendage cut and the stuff rule. The rated frames were
evaluated 8 times across all branches, so the small lead over box-only is optimistic.

What it does better than YOLO: occluders crossing the box. On park1 R52_6465 (an in-focus grass blade
in front of an out-of-focus bird) YOLO's mask leaks into the leaves, the sharpest quarter of its
outline lands on them, and the frame rates likely (0.73). This finder's mask excludes the blade and
the leaves, and the same model then rates the frame wrongpart (0.00).

Known limits:

- Close-ups larger than the region are under-segmented (head or breast only), because the ring model
  absorbs the subject's other colours.
- Backlit birds in trees are missed.
- It cannot tell a thing from stuff by colour alone. When the AF box sits on a branch, the branch is
  often returned as the subject; the stuff rule catches about a third of those frames.
- The focus model reacts to the exact outline: dilating YOLO's own masks by 2 px changes about 10 % of
  its decisions.

Reproduce:

```
MAGPIE_SUBJECT_CLASSES=bird <Magpie detector venv>/bin/python tools/subject/prep.py    # test set + YOLO reference
python3 tools/subject/eval.py yolo                                                 # reference OOF
python3 tools/subject/run.py OUT --lib build/libsharp.so -j 12
python3 tools/subject/eval.py OUT --iou-only                                        # tuning (unrated frames)
python3 tools/subject/eval.py OUT                                                   # rated frames
```

The CMake option `SHARP_SUBJ_TUNE` (off by default) adds tuning hooks: `SHARP_SUBJ` environment
overrides and `sharp_subject_rgb_feat`.

## Subject mode (`sharp_measure_mask_u8`, `sharp_subject_rgb_seeded`)

The box features rate the AF box. When the box lags a moving subject, or sits on a part of the subject
outside the depth of field, the subject can be sharp while the box is not. Subject mode rates the
sharpest zone of the subject instead, wherever the box sits. Magpie computes it from three subject
sources: the finder above seeded from the AF box ("Camera"), YOLO's mask, and YOLO's mask cleaned by
the seeded finder ("Hybrid").

### Mask-aware features (`sharp_measure_mask_u8`)

```c
typedef struct sharp_subject_features {
    float es_c50_best, es_n50_best, ob_q25_best;   /* the sharpest zone of the subject */
    float es_c50_all,  es_n50_all,  ob_q25_all;    /* all qualifying subject tiles */
    int   tiles_q, tiles_total, zone[4];           /* zone: the sharpest zone, image px */
    float ms;
} sharp_subject_features;
```

- The mask (width x height, > 0 = subject) is dilated by 8 px (square) into the band, so the outline
  counts. The region is the band's bounding box plus the usual 32 px margin; its long side is capped at
  2048 px around the mask's centroid.
- The same v3 kernel runs on the region, compiled a third time under `SHARP_KERNEL_MASK`
  (`kernels_<isa>_mask.cpp`, `_mask_dbg.cpp`; the normal and debug kernels keep their machine code).
  After the coarse coherence, every half-res sample outside the band gets coherence -1, so it feeds no
  edge candidate (es_*, es_n, es_c) and no outline point.
- A 160 px tile of any of the 16 grids is measured only when at least half of its half-res samples lie
  in the band (`SHARP_MASK_COVER`, default 0.5). Each measured tile is recorded with its grid and
  lattice position, and each outline candidate with its blur, weight and pass flag.
- `*_all`: es_c50 / es_n50 as `sharp_features` (mean over the grids of the per-grid median of the
  qualifying tiles) and ob_q25 over the band's outline points.
- `*_best`: per grid, every block of Z x Z lattice-adjacent tiles (Z = `SHARP_MASK_ZONE`, default 3, chosen
  on unrated frames by Magpie's `analysis-scripts/focus_abs/subject_mode.py select`)
  with at least half its tiles qualifying for es_c; the block value is their median es_c, and the grid's
  best block wins. `es_c50_best` averages the best blocks over the grids, `es_n50_best` the medians of
  es_n over the same blocks. `zone` is the best block over all grids. `ob_q25_best` is the weighted q25
  outline blur of the points inside the zone (at least 20 accepted and 50 candidate points, as the box
  rule).
- `tiles_q` is the most es_c-qualifying tiles at any grid, `tiles_total` the most tiles that met the
  coverage at any grid.
- `SHARP_E_SMALL` when the band's bounding box is under 32 px a side (an empty mask included); the
  features are NaN and `zone` is -1 where nothing qualified.
- `sharp_measure_mask_debug_u8` fills `sharp_debug` for the mask call's region (`box` = the band's
  bounding box in crop pixels, `tiles` = the tiles that met the coverage, `features` = the kernel's box
  features on the band). Its subject features are bit-identical to `sharp_measure_mask_u8`.

### Occluder rejection (`sharp_measure_mask_ex_u8`)

A foreground object in focus that crosses the subject (a leaf, a twig, a grass blade, a fence wire in
front of a soft bird) puts sharp edges into the subject's band and lifts the all-tiles features. With
`flags & SHARP_MASK_REJECT` the extended call drops the tiles such an object crosses
(`src/occluder.cpp`, half-resolution maps of the region, scalar code):

- Maps: `S` = the steepest full-res gradient of G0.5(Y) in each 2 x 2 block over the local range of
  the binned image (the kernel's es scale without its grain term); the gate = local range >= the
  kernel's floor and structure-tensor coherence >= the kernel's threshold; `key` = the half-res
  gradient (the candidate order); the edge orientation from the structure tensor.
- Seeds: gated samples with `S >= 0.32` in a ring 16 half-res samples wide just outside the band of
  the mask. `exclude` (pixels of the mask known not to be the subject) is removed from the mask before
  the ring is placed, so an occluder there is seeded too.
- Flags: gated band samples with `S >= 0.30` within 12 samples (24 px) of a seed. They then grow along
  their own edge line: each flag carries the orientation of the flag it grew from, and reaches
  samples up to 16 samples along that edge and at most 1 sample off it whose orientation is within
  20 degrees, for at most 300 samples. A twig that crosses the whole subject is followed across
  low-contrast stretches, while the subject's texture and outline, which turn, stop the growth.
- A tile is rejected when at least one quarter of its strongest candidates (the top 10 % of its gated
  band samples by `key`) are flagged. Outline points on or next to a flagged sample are dropped.
- `out` then holds the features of the kept tiles and points; `ex` the counts and the features before
  rejection; `tiles` (optional) every tile that met the coverage with its `occ_frac` and `rejected`.
  When every tile is rejected the es features are NaN, unless `SHARP_MASK_KEEP_ALL`.
- `flags` 0 with `exclude` NULL gives `sharp_measure_mask_u8`'s features bit for bit. The environment
  variables `SHARP_OCC_SEED`, `_LOW`, `_RHO`, `_FRAC`, `_XSEED`, `_FLOOD`, `_GAP`, `_DANG` override the
  constants for tuning runs (`_DANG 0` gives isotropic growth, `_FLOOD 0` no growth).

The constants were chosen in Magpie on unrated frames only (a pseudo-label from the AF-box band on frames
whose AF box sits on the subject, and 640 synthetic sharp twigs pasted on 160 real frames, half of
them on a blurred copy); see Magpie's `docs/viewer/FOCUS-MODEL.md`. `tests/subject_mode_test.cpp` checks that a sharp bar
across a blurred subject is rejected (0.1486 before, 0.1232 after, clean 0.1219), that a clean subject
loses no tile, that an excluded bar inside the mask is rejected, and the keep-all fallback. The
rejection costs 3.8 ms on that 1000 x 800 test scene; in Magpie the extended call takes 14.4 ms median
per subject against 7.4 ms for the plain call (0.56 Mpx median region, Zen 5, AVX-512 kernel).

### Seeded subject finder (`sharp_subject_rgb_seeded`)

`sharp_subject_rgb_seeded(rgb, w, h, stride, box, seed, out, mask)` is `sharp_subject_rgb` with an
optional prior mask. `seed == NULL` gives exactly `sharp_subject_rgb` (checked bit for bit on all 836
crops of the test set, `tools/subject/seed_equiv.py`). With a seed (for example YOLO's mask; `box` = the
seed's bounding box):

- The foreground colour model comes from the seed's core: seed cells whose chamfer depth is at least
  0.4 of the deepest, weighted by (depth / max depth)^2. The background model comes from outside the
  seed dilated by 0.15 sqrt(seed cells).
- Occluders: per colour cluster, the cells within Mahalanobis distance 3 of the cluster colour form
  8-connected components. A component that reaches outside the dilated seed and is thin inside it
  (inner depth up to 0.35 of the seed's deepest) is an occluder when it covers at least half of the
  cluster inside the seed. Occluder cells join the background sample with the ring's weight, so a branch
  across a bird is cut out while subject colours that also occur outside the seed stay.
- The salient-blob fallback competes by objectness times the share of the seed core it covers, so a
  sharp leaf beside the seed does not replace the subject.
- The returned mask is the seed AND the finder's mask, plus finder pixels inside the seed's bounding
  box and near the seed (within 3 x 0.08 of the long side) that connect to that intersection.
- `conf 0`: the finder separated nothing; Magpie then keeps the seed.

On the 743 frames of the test set with a YOLO mask: conf 0 on 27; the hybrid/YOLO area ratio has
median 0.963 (p5 0.596, p95 1.073), 9.1 % of the frames lose more than 30 % of the YOLO area, and the
median share of the hybrid mask outside YOLO's is 0.008. Known limit: camouflaged subjects (a dark
bird on a dark trunk, a close-up of plumage matching the background) keep only part of the YOLO mask,
because colour cannot separate them.

### Hybrid finder (`sharp_subject_rgb_hybrid`)

`sharp_subject_rgb_hybrid(rgb, w, h, stride, box, seed, cam, out, mask, how)` is the seeded call
checked against a second mask `cam`, in Magpie the Camera source's mask (the finder seeded from the AF
box). The seeded finder sometimes keeps a thin in-focus occluder (a grass blade, a leaf strip) that
lies inside the YOLO mask and has the subject's colour; the AF-box finder, seeded differently, often
cuts it out. The colour models and `conf` are those of the seeded call.

- `cam` NULL or empty, or `seed` NULL: exactly the seeded call, bit for bit, `*how = 0`.
- The camera mask is used only when it agrees with the seed: at least 4 of the finder's cells are
  camera cells (half or more of the cell's pixels), at least half of them lie in the seed, and they
  cover at least 30 % of the seed core's weight. Otherwise (the AF-box finder found something else or
  a sliver) the result is the seeded call's, `*how = 0`.
- When used (`*how = 1`): the 8-connected parts of (seed AND finder mask) outside the camera mask whose
  largest inner chamfer distance is at most 0.15 of (seed AND finder mask)'s are removed, and the
  near rule does not add them back. Thicker parts stay, so a multi-coloured subject that the AF-box
  finder under-segments keeps its coverage.

Measured on Magpie's 840 test crops (836 plus R52_6464-6467): the camera mask was used on 502 and not on
245 (the rest have no seed or no camera mask). On the 520 unrated frames with a seed, IoU with the
seeded mask has median 1.000, 51 frames under 0.99 and none under 0.9; on 53 frames where YOLO is clean
and the camera mask under-segments, none loses more than 10 % of the mask. Literal intersection of the
seed core with the camera mask was rejected: 7 of those 53 lost more than 10 %, and on R52_6465 the
mask spread onto the leaves. Cost over the seeded call: +1.3 ms median per crop (71.6 vs 70.3 ms,
single thread on a loaded machine).

### Accuracy and speed in Magpie

Magpie (branch `subject-mode`, `analysis-scripts/focus_abs/subject_mode.py eval`) rates the Subject mode
with `p = logistic(b0 + b_c es_c50_best + b_n es_n50_best + b_ob ob_q25_best)` per source, on the 249
frames the author rated (91 sharp; leave one burst out, 95 % intervals from 2000 burst-cluster bootstrap
draws; pass = sharp or likely against the rating sharp; the all-fail classifier scores 0.635):

| Subject mode, source | Accuracy [95 % CI] | AUC | Kept | Wrongpart caught |
|---|---|---|---|---|
| Camera (finder from the AF box) | 0.763 [0.689, 0.826] | 0.831 | 0.703 | 0.754 |
| YOLO mask | 0.735 [0.670, 0.797] | 0.803 | 0.593 | 0.836 |
| Hybrid (seeded finder) | 0.775 [0.712, 0.834] | 0.839 | 0.659 | 0.885 |
| Hybrid, `*_all` instead of `*_best` | 0.803 [0.734, 0.863] | 0.858 | 0.714 | 0.902 |
| Hybrid, bounding box fed to `sharp_measure_u8` | 0.711 [0.654, 0.775] | 0.783 | 0.582 | 0.754 |

The shipped AF-box model scores 0.831 on the same frames (in sample), so the Subject mode is a second
view for frames whose box lagged, not a replacement. The mask-aware call beats the bounding-box
baseline by 0.03 to 0.06 in accuracy and AUC for every source. `*_all` scores higher than `*_best`
on the rated frames; the zone (3 x 3, cover 0.5) was chosen on unrated frames before the ratings
were read (mean AUC against a pseudo-label: 1 x 1 0.699, 2 x 2 0.759, 3 x 3 0.837 at cover 0.5), and
both are reported. The full table, the 8 lagged-box frames and the R52_6465 case are in Magpie's
`docs/viewer/FOCUS-MODEL.md` ("Subject mode and subject sources").

Speed (Zen 5, AVX-512 path): the seeded finder alone 28.0 ms median, 60.9 ms p95, 168.8 ms max per
crop (flat regions cost 130 to 180 ms in the max-flow). In Magpie, Camera end to end (region decode,
finder, both feature calls, Python glue) is 117.6 ms median per frame in one process and 204.8 ms at
the viewer's `-j 2` (4 workers).

## Clipped blocks in the noise estimate (clip-noise)

**Problem.** `noise_sigma`, `noise_ref` and the grain energies are medians over the flattest quarter of
the 16 px blocks of the analysed region (box + 32 px), by mean local range. A blown sky (grey 255) or a
crushed shadow (0) has zero range and zero residual variance, so its blocks won that quarter: on frames
with a large clipped area `noise_sigma` came out NaN (median block sigma 0) or far too low, the grain
estimate read the wrong blocks, the NLF-normalised features were scaled wrongly, and with a NaN noise
there were no outline points. In the Magpie viewer cache 59 of 6649 frames had `noise_sigma` NaN. On one
ISO 800 frame 738 of the 1137 selected blocks had 1/16 or more of their pixels clipped and 616 had
sigma 0; on an ISO 1600 frame the estimate was 0.42 against 0.63 on a clean part of the same box.

**Change.** A pixel is clipped when its grey level is >= 254 or <= 1 (`CLIP_HI` 253.5, `CLIP_LO` 1.5 in
`internal.h`): JPEG coding and the camera's tone curve leave blown areas at 254 - 255 and crushed ones at
0 - 1, and genuine mid-tone noise does not reach them. A block with more than 16 of its 256 pixels clipped
(`CLIP_MAX_PX`; at that share its residual variance is at most about 6 % low) is left out of the
selection before the range quantile is taken, so clipped blocks neither win the quarter nor move the
threshold. The same `ok` flag gates the grain estimate (`grain.cpp`) and the texture blocks. When every
block is clipped the estimate stays NaN. Regression test: `tests/sharp_test.cpp` "clipped areas" (a
textured noisy scene with 45 % blown, at 255 or near-white noisy 252, plus a crushed strip must match the
clean region's own estimate within 5 %; the old code gave 20 % low noise and 3.6x too much grain at 252).

**Evaluation** (Magpie viewer box-only batch path, embedded JPEG, old and new library on the same frames:
the 854 frames of the labelled set used for the RAW study, the 59 NaN frames, 1000 random cached frames;
1790 frames in all):

- 264 frames change; every frame with no clipped pixel in the region (842) is bit-identical.
- `noise_sigma` NaN: 59 -> 0.
- Among the 199 frames with a finite estimate before and after that changed: new / old median 1.004,
  5 - 95 % 0.999 - 1.555, 178 up and 21 down, 23 frames change by more than 10 % (up to x375, where the
  old estimate was 0.002). Clipped blocks bias the estimate down, so the fix mostly raises it.
- Library p (`fa_p` in Magpie): changed on 255 frames, median |dp| 0.0017, 95th percentile 0.146, max 0.47;
  the band changed on 22 frames.
- On the 854 labelled frames only 36 frames change (|dp| at most 0.0043).

AUC against the author's ratings (latest rating per frame, positive = sharp, negative = slightly soft /
soft / very soft, frames tagged no subject or wrong part dropped; 1208 frames, 754 sharp, 75 bursts;
paired bootstrap over bursts, 2000 draws):

| ISO | n | library p, old -> new | diff [95 % CI] | 5-feature LOBO model, old -> new | diff [95 % CI] |
|---|---|---|---|---|---|
| all | 1208 | 0.7950 -> 0.7970 | +0.0021 [-0.0002, +0.0063] | 0.8437 -> 0.8443 | +0.0006 [-0.0011, +0.0025] |
| < 1600 | 149 | 0.9042 -> 0.9066 | +0.0024 [-0.0092, +0.0288] | 0.9699 -> 0.9727 | +0.0028 [-0.0004, +0.0102] |
| 1600 - 5000 | 714 | 0.8070 -> 0.8087 | +0.0016 [-0.0003, +0.0053] | 0.8865 -> 0.8872 | +0.0006 [-0.0008, +0.0028] |
| >= 6400 | 345 | 0.7281 -> 0.7282 | +0.0000 [-0.0003, +0.0006] | 0.6288 -> 0.6274 | -0.0014 [-0.0071, +0.0024] |

The 5-feature model is a leave-one-burst-out L2 logistic (lambda 5) on library p, es, es_q75, the hf
term and ob_med with an interaction with log2(ISO / 1600). The fix is neutral to slightly positive on
ranking; no interval excludes zero. Its point is correctness on clipped frames (finite noise, outline
points, the right grain), which the rated set holds few of.

Speed (`tools/hiso/bench_crops.py`, 453 crops, 5 passes, one pinned core, machine not idle): AVX-512
5.77 -> 5.91 ms per frame, AVX2 6.42 -> 6.54 ms per frame (the clipped-pixel count per block).

## High-ISO experiments not merged

These branches prototyped further ideas for the high-ISO problem and were not merged into main.
Figures are the branches' own; none of this code ships.

- **hiso-burst** (`429a152`): make features relative to the frame's own burst (contrast or
  es_c50 minus a burst quantile, within-burst rank, or an NLF-driven shrinkage mix), so that
  in-camera loss of fine detail shared by a burst cancels. Against the default model (OOF AUC
  0.795), the burst-relative specs scored paired OOF AUC differences of -0.007 to +0.003 and
  worse LOBO (0.715-0.735 against 0.743); the shrinkage mix picked slope 0 in all 53
  leave-one-burst-out folds, i.e. it reduces to the default model. Rejected: no burst-relative
  spec beats the plain per-frame contrast out of fold.
- **hiso-dct** (`d05c449` prototype, `dc991be` re-test): sharpness statistics from the
  dequantised JPEG DCT coefficients instead of pixel-domain gradients. The camera's luma
  quantisation table zeroes most AC coefficients past radius 5, and every noise-subtracted DCT
  statistic drifted more on the ladder than `es_c50 - es_n50`; the best addition
  (`dct_midshare`) gave OOF AUC +0.029 [-0.008, +0.079] but ladder pass agreement fell to
  0.956/0.950/0.931/0.881 against the default's 0.975/0.975/0.962/0.906, and no DCT feature beat
  the contrast's univariate AUC of 0.808. A follow-up re-test on the real fixed-scene ISO ladder
  confirmed the cull: the DCT features ranked defocused frames above the sharp target at most
  ISOs (margins -1 to -6 SD). Rejected on both rounds.
- **hiso-dn** (`0b22121`): edge-preserving denoise (self-guided filter, bilateral, or 1-D
  oriented smoothing, scaled by the NLF) before the fine gate and the G0.5 value, tried in 25
  variants. Mild filters do not flatten the real ladder's contrast drift (0.030 at ISO <= 1600
  against 0.023 at >= 3200 on main); filters strong enough to flatten it cost full-set OOF AUC
  (-0.014 [-0.048, +0.015] to -0.029 [-0.075, +0.007]) and synthetic-ladder pass agreement at
  25600 (0.874-0.887 against 0.906). The best neutral variant is a wash: +0.003 [-0.021, +0.028].
  Rejected: no variant both flattens the drift and holds accuracy or ladder agreement.
- **hiso-lpc** (`b624188`): local phase coherence (LPC-SI style log-Gabor banks) as a
  grain-independent detail measure, about 57 variants screened. On noise-free synthetic step
  edges the coherence stayed at 0.96-0.99 across blur sigma 0.5-2.5 px, i.e. it barely tracks
  focus at these scales; the best variant added to the default model gave paired OOF AUC -0.005
  [-0.024, +0.015], and in place of `es_c50` it cost -0.102 [-0.174, -0.030]; on the real
  fixed-scene ladder it separated the sharp series from the defocused ones at AUC only 0.60-0.63
  against 1.00 for the contrast. Rejected: not ported to C++.
- **hiso-scale** (`3886301` prototype, `d103370` real-ladder check): measure the fine/coarse
  contrast at a value scale (G0.5/G1/G1.5) chosen per frame from its own signal-to-grain ratio,
  instead of always at G0.5. The adaptive rule (threshold T = 3, chosen label-free on the ladder)
  gave OOF AUC +0.008 [-0.001, +0.022], no better than a plain fixed-scale spec, and a fixed G1
  scale gave +0.026 [-0.004, +0.057] but worse ladder pass agreement at 12800 (0.931 against
  0.962). The real-ladder check (one scene, series A, ISO 50-25600) found the drift persists at
  every scale: at ISO >= 3200, mean drift is -0.55 sd at G0.5, -0.26 at G1, -0.11 at G1.5, but
  separation from the defocused series also falls (1.29/1.37/1.88 respectively). Rejected: the
  gains are inside the paired CI noise and the adaptivity never triggers on real frames.
- **tone-exp** (`1185aca`): brightness shifts, tone curves, local-contrast normalisation,
  denoisers, unsharp masking, a clip mask, and several RAW re-renders (bilinear or
  Malvar-He-Cutler demosaic, multiple EV, exposure rules) of the box, to see if any pre-filter
  makes sharpness easier for the library to see. No variant's paired OOF AUC difference against
  the baseline has a confidence interval excluding 0. Rejected: the library is unchanged; the two
  dev-build hooks and the RAW timing harness are not applied or verified.
- **hiso-cum** (`c124417`): a grain-corrected 4th-cumulant (kurtosis) ratio of band-pass and
  gradient responses, with the grain's contribution removed per pixel. The premise fails because
  real grain itself has non-zero excess kurtosis in the fine bands (high-pass +1.4 to +1.8 at ISO
  400-1600): on the synthetic ladder, ISO 25600 pass agreement drops from 0.906 to 0.855, and on
  the real2 in/out-of-focus series the pooled AUC falls from 0.97 to 0.87. Coarse-band ratios are
  noise-invariant but carry no signal on the full set. Rejected, no C++ port.
- **hiso-temporal** (`3e9e461`, `f858b6d`): use burst time structure, rather than only the
  per-frame `p`, to pick the sharpest frame: within-burst ranking scores, an aligned
  frame-to-frame comparison of AF-box content, and a temporal grain estimate. Only `es_c50` as a
  within-burst ranking score beat the library's `p` (ordinal pairs +0.065 [+0.021, +0.097]);
  neither the aligned comparison nor the temporal grain estimate beat `es_c50` or the default
  model out of fold. On the controlled focus sweep (R52_8000-8501, a static halftone card, ISO
  800, 183 mm, f/2.8, three hand-turned sweeps; R52_8000 the in-focus anchor), within-sweep pair
  accuracy in the near-focus window was: negative `ob_q25` 0.994, `t_r_raw` 0.992, `es_c50`
  0.886, logit `p` 0.883, old `es` 0.576; `p` picks the wrong keeper in 2 of 3 sweeps because the
  halftone texture inflates `noise_ref` (2.9 against 1.15 away from focus) and `ob_q25` is
  imputed on frames with few tiles. On synthetic noise at ISO 12800/25600, `es_c50` ranks
  0.69/0.39 and negative `ob_q25` 1.00/0.97. The temporal-grain mechanism itself is rejected; the
  aligned frame-to-frame comparison works on this clean, controlled data, so its earlier
  rejection on field bursts was an auto-ISO confound, not a flaw in the mechanism.
- **hiso-ideas** (`0c33531`): three cheap variants prototyped behind `SHARP_PROTO`. Fine-pair
  outline blur `obf` (the G1/G2 gradient-peak ratio at outline points, resolving blur below
  `ob_q25`'s 0.5 px floor) fixes most of the real2 calibration miss (13 of 18 in-focus frames
  reach p >= 0.5 against 7 of 18 for `ob_q25`) but adds no full-set gain (AUC +0.001 to +0.004)
  and fails the ladder (5-7 frames lost per rung at 6400/12800, 0.868 at 25600). Fine-gate share
  `rho` (the es_c candidate count over the es_n candidate count) gives AUC +0.035 [-0.017,
  +0.094] as a fourth model term but is not noise-invariant (17 fail-to-pass flips at ladder
  25600). Outline-blur form variants (`ln(ob_q25)`, no 0.5 px floor) gave no gain. All culled;
  the leads below are kept open.

Open leads: ranking frames within a burst by `ob_q25` (see hiso-temporal above); a noise-robust
`obf` that keeps its real2 calibration fix without failing the ladder; a grain-invariant `rho`;
and the R52_6489/R52_6490-type frames (see "Tile coverage (hiso-cover)"), where the fine-over-outline
contrast is absent although the frame looks sharp.
