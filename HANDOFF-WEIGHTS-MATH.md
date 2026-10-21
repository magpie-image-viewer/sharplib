# Handoff: Porting the Weights & Scoring Math into Sharplib

Written 2026-10-21.
**Target Directory for New Agent**: `/home/yaro/personal-repos/r52-viewer/sharplib`
**Goal**: Move the core math of the Fusion Score and weights system from Magpie (`magpie/field/merged.py`) into the C++17 `sharplib` library layer.

---

## 0. Standing Constraints & Sharplib Invariants

1. **Language & Toolchain**:
   - C++17, standard library only (no Boost, no external dependencies).
   - CMake build: `cmake -S . -B build` followed by `cmake --build build -j`.
   - Test runner: `ctest --test-dir build --output-on-failure`.
   - Formatting: `clang-format` for C/C++ headers/sources; `ruff format` for Python scripts.
2. **C ABI Stability**:
   - Public declarations live in `include/sharp/` (included by `include/sharp.h`).
   - C linkage: `extern "C"`, returning `ic_status` (`SHARP_OK = IC_OK = 0`).
   - Struct layouts must be append-only. When adding a new struct, register its size in `src/api_measure.cpp` `sharp_struct_size` and update `SHARP_STRUCT_*` in `include/sharp/core.h`.
3. **Determinism & Precision**:
   - Deterministic and cross-ISA consistent. Element-wise float math should agree bit-identically across scalar/AVX2/AVX-512, or within float32 precision for transcendentals (`exp`, `log`, `hypot`).
4. **No Regressions**:
   - Sharplib must pass all existing 28 CTest targets (`ctest --test-dir build`).
   - Bit-equivalence or epsilon agreement ($\le 10^{-6}$) with Python `field/merged.py` on the evaluation suite.
5. **Sibling Checkout**:
   - Magpie repository is located at `../magpie` (or `/home/yaro/personal-repos/r52-viewer/magpie`).
   - Ground truth evaluation script: `../magpie/analysis-scripts/ssde/single_frame_eval.py`.

---

## 1. What Needs to Move: The Fusion Weights System Math

Currently in `magpie/field/merged.py`:
The Fusion Score is evaluated across either a single frame or an entire burst of frames. It consists of:
1. **Input Normalization / Standardization**:
   - Noise term $L_n = \text{clip}(\log_2(sn\_ref / s_0), lo, hi)$ with:
     - $s_0 = 2.10038161277771$
     - $lo = -0.21091073250140494$
     - $hi = 2.0894913287535988$
   - 3 Box features standardized as $z_i = \text{clip}((x_i - \mu_i) / \sigma_i, -6.0, 6.0)$, missing replaced by median:
     - `fa_p`: median $0.26153600215911865$, $\mu = 0.3264816293254336$, $\sigma = 0.2524057026376239$
     - `fa_tile75`: median $0.2067818591407675$, $\mu = 0.20440839658844565$, $\sigma = 0.047903152468782566$
     - `x_E`: median $-0.39304790446015525$, $\mu = -0.3620851469786237$, $\sigma = 0.5552438301734667$
     *(Note: If `box_src == 'jpeg'`, `fa_p` and `fa_tile75` use J5 standardization before clipping).*
   - `les` $= \ln(es\_n50)$ if $es\_n50 > 0$ else NaN.
   - `tdf` and `tdm` (Detail SNR fine and mid bands, log10 units).

2. **Stage A 12-Term Vector $\Phi$**:
   $$\Phi = [z_0, z_1, z_2, L_n z_0, L_n z_1, L_n z_2, \text{les}, L_n \text{les}, \text{tdf}, L_n \text{tdf}, \text{tdm}, L_n \text{tdm}]$$
   Missing terms ($\text{les}, \text{tdf}, \text{tdm}$) enter as NaN.

3. **Stage A Shipped Weights**:
   - Default / Dynamic (`STAGE_A`, refit with $\lambda=11$):
     `[0.118275163344096, 0.599555, -0.01485877086193905, -0.14583832690149462, -0.292327, -0.03615350234809596, 3.343913080160574, -1.7336143849902974, 2.425164, -0.755172, 3.267474, -0.075129]`
   - Static Stacks (`STAGE_A_STATIC`):
     `[0.118275163344096, 0.9967567509197369, -0.01485877086193905, -0.14583832690149462, -0.32511711012482036, -0.03615350234809596, 3.343913080160574, -1.7336143849902974, 1.260957, -0.324408, 6.673153, -1.855408]`
   - Registration blend:
     $$\text{gate} = \frac{1}{1 + \exp(-0.3 \cdot \text{clamp}(\Delta_{\text{reg}} - 10.0, -50.0, 50.0))}$$
     $$w_A = (1 - \text{gate}) \cdot \text{STAGE\_A\_STATIC} + \text{gate} \cdot \text{STAGE\_A}$$

4. **Burst Centering ($C$)**:
   - For an array of $N$ frames: column medians $\text{med}_j = \text{median}_{i, \text{valid}}(\Phi_{ij})$.
   - $D_{ij} = \Phi_{ij} - \text{med}_j$ (where $\Phi_{ij}$ is valid, else $0$).
   - $C_i = \sum_j w_j D_{ij}$.
   - For a single frame alone ($N=1$): $C = 0$.

5. **Stage B Blur Disc ($\hat{u}$)**:
   - Shipped coefficients:
     - $b_0 = 1.4704298903366864$
     - $b_{Ln} = 0.4354692920030345$
     - $b_C = -0.3684312233548974$
     - $b_{zp} = 0.0$
     - $b_{zt} = -0.3478517617387973$
     - $b_{zx} = -0.2628011677007488$
     - $b_{les} = 0.0$
   - $\hat{u} = b_0 + b_{Ln} L_n + b_C C + b_{zt} \text{med}(z_1) + b_{zx} \text{med}(z_2)$.
   - Single frame alone: medians are the frame's own $z_1, z_2$; $C = 0 \implies \hat{u}_{\text{one}}$.
   - $u_{\text{abs}} = \hat{u}_{\text{one}}(b) + (\hat{u} - \hat{u}(b))$ where $b$ is the best frame in the burst (lowest $\hat{u}$). For single frame: $u_{\text{abs}} = \hat{u}$.

6. **Score & Level**:
   - System limit: $u_{\text{lim}} = \log_2 \text{hypot}(D_{\text{pix}}, \text{airy}) + \beta L_n$ ($D_{\text{pix}} = 0.9$, $\beta = 0.12$).
   - Excess blur: $e = u_{\text{abs}} - u_{\text{lim}}$.
   - Absolute Score: $S = 100 \cdot 2^{-\max(0, e)}$.
   - Probability of blur < 3 px: $\text{logit} = K_{\text{slope}} \cdot (\log_2(3.0) - \hat{u})$, with $K_{\text{slope}} = 2.5222947846108834$.
     $p_{\text{blur3}} = \frac{1}{1 + \exp(-\text{logit})}$.
   - Focus Levels:
     - $S \ge 74 \implies \text{Sharp (0)}$
     - $S \ge 45 \implies \text{Likely (1)}$
     - $S \ge 28 \implies \text{Soft (2)}$
     - Else $\implies \text{Very Soft (3)}$
   - Caps:
     - If `fa_tile75` is NaN (no edge tile) or $sn\_ref > 13.1123$ (noise ceiling): capped at `Likely` (level index at least 1).

7. **J5 Fallback (when $sn\_ref$ is missing / non-positive)**:
   - $z_{\text{fa\_p}} = \text{clamp}((fa\_p - 0.555512697) / 0.33875750, -6, 6)$ (missing $\to 0.630627$)
   - $z_{\text{fa\_tile75}} = \text{clamp}((fa\_tile75 - 0.24913218) / 0.06118595, -6, 6)$ (missing $\to 0.251022$)
   - $\text{logit} = 0.6373714 + 0.500094 \cdot z_{\text{fa\_p}} + 1.122099 \cdot z_{\text{fa\_tile75}}$
   - $p = \text{sigmoid}(\text{logit})$. Levels: $p \ge 0.82 \implies \text{Sharp}$, $p \ge 0.45 \implies \text{Likely}$, else $\text{Soft}$.

---

## 2. Recommended C++ API Design in Sharplib

### 2.1 Header: `include/sharp/fusion.h` (included by `include/sharp.h`)

Define clean, C-compatible structs:

```c
#ifndef SHARP_FUSION_H
#define SHARP_FUSION_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sharp_fusion_input {
    double sn_ref;      /* Reference-exposure Frame Noise (<= 0: triggers J5) */
    double fa_p;        /* Box p (NaN if missing) */
    double fa_tile75;   /* Coherent edge steepness (NaN if missing) */
    double x_E;         /* RAW Edge Width (NaN if missing) */
    double es_n50;      /* Coarse edge steepness for les = ln(es_n50) */
    double tdf;         /* Detail SNR fine band */
    double tdm;         /* Detail SNR mid band */
    double airy;        /* Diffraction disc in sensor px (0 if unknown) */
    int32_t box_src;    /* 0 = RAW Box, 1 = JPEG Box */
} sharp_fusion_input;

typedef struct sharp_fusion_result {
    int32_t model;      /* 0 = Main, 1 = J5 */
    double score;       /* S, 0 to 100 */
    int32_t level;      /* 0=Sharp, 1=Likely, 2=Soft, 3=VerySoft */
    int32_t capped;     /* 0=None, 1=NoEdge, 2=OverNoise */
    double u_hat;       /* Estimated blur log2 px */
    double u_abs;       /* Burst-anchored blur log2 px */
    double u_lim;       /* System limit log2 px */
    double e;           /* Excess blur u_abs - u_lim */
    double p_blur3;     /* P(D < 3px) */
    double logit;       /* Logit of p_blur3 */
    double c_term;      /* Stage A burst-centred term C */
} sharp_fusion_result;

/* User overlay balances (optional) */
typedef struct sharp_fusion_user {
    double b[4];        /* 4 noise band balances in [-1, +1] */
    double w_inputs[6]; /* Optional log2 multipliers for inputs */
    double c_shift;     /* Intercept shift */
    double n_scale;     /* Noise scale */
    double h_scale;     /* High-noise tile75 scale */
} sharp_fusion_user;

/* Single frame scoring: C = 0, medians = frame's own values */
SHARP_API ic_status sharp_fusion_score_single(
    const sharp_fusion_input *input,
    const sharp_fusion_user *user,   /* NULL for shipped defaults */
    sharp_fusion_result *out
);

/* Burst scoring: handles burst-centering and best-frame anchoring */
SHARP_API ic_status sharp_fusion_score_burst(
    const sharp_fusion_input *inputs,
    int32_t count,
    double max_reg,                  /* max registration displacement (px); NaN for unadjusted */
    const sharp_fusion_user *user,   /* NULL for shipped defaults */
    sharp_fusion_result *outs
);

/* Diagnostic: returns linear weight of an input at a given Ln */
SHARP_API ic_status sharp_fusion_weight_at(
    int32_t input_index,             /* 0: fa_p, 1: fa_tile75, 2: x_E, 3: les, 4: tdf, 5: tdm */
    double ln,
    double max_reg,
    double *out_weight
);

#ifdef __cplusplus
}
#endif
#endif
```

### 2.2 Implementation: `src/fusion.cpp`
- Implement standardizations, `STAGE_A`, `STAGE_A_STATIC`, logistic transition for `max_reg`, Stage B dot products, and bounds clipping.
- Use SIMD or standard vectorization where appropriate, or clean portable C++17 with standard float/double math.
- Add `src/fusion.cpp` to `CMakeLists.txt` under the library sources.

### 2.3 C ABI & Python Bindings:
- Update `src/api_measure.cpp` (if registration in `sharp_struct_size` is needed).
- In `python/sharplib.py`, expose ctypes mappings for `sharp_fusion_input`, `sharp_fusion_result`, and wrappers `fusion_score_single(...)`, `fusion_score_burst(...)`.

---

## 3. Step-by-Step Execution Plan for the Agent

1. **Orientation**:
   - Check build:
     ```sh
     cmake -S . -B build
     cmake --build build -j
     ctest --test-dir build --output-on-failure
     ```
2. **Add Header**:
   - Create `include/sharp/fusion.h` with the public API and struct declarations.
   - Include it in `include/sharp.h`.
3. **Implement C++ Math**:
   - Create `src/fusion.cpp`.
   - Add constants, standardizations, Stage A weights, Stage B weights, median-finding, limit calculations, and scoring.
   - Wire `src/fusion.cpp` in `CMakeLists.txt`.
4. **Add Unit Test in CTest**:
   - Create `tests/fusion_test.cpp`.
   - Test single-frame calculations, J5 fallback, burst-centering with multiple frames, and cap conditions against precomputed reference values.
   - Add test executable to `CMakeLists.txt` under `tests/`.
   - Run `ctest --test-dir build -R fusion`.
5. **Add Python Bindings in `python/sharplib.py`**:
   - Map structs with ctypes.
   - Add wrapper methods.
6. **Equivalence Verification with Magpie**:
   - Compare outputs of `sharplib.fusion_score_burst` and `magpie.field.merged.burst_explain` on real frame feature dicts (from `magpie-data/_scratch/ssde-val/`).
   - Difference must be $< 10^{-5}$ across all outputs (`score`, `u_hat`, `e`, `logit`, `p_blur3`).
7. **Code Cleanliness**:
   - Format: `clang-format -i include/sharp/fusion.h src/fusion.cpp tests/fusion_test.cpp`.
   - Python: `ruff format python/sharplib.py`.

---

## 4. Key References
- Magpie Fusion Score Reference: `/home/yaro/personal-repos/r52-viewer/magpie/field/merged.py`
- Magpie Single Frame Evaluation Suite: `/home/yaro/personal-repos/r52-viewer/magpie/analysis-scripts/ssde/single_frame_eval.py`
- Sharplib Architecture & ABI Guide: `/home/yaro/personal-repos/r52-viewer/sharplib/CLAUDE.md` and `/home/yaro/personal-repos/r52-viewer/sharplib/docs/API.md`
