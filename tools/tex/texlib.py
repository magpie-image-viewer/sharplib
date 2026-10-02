# SPDX-License-Identifier: GPL-3.0-or-later
"""Texture-sharpness measure (hiso-tex), Python reference of the library's `tx_*` fields.

Operators (as the C++ kernel computes them):
  b2  = G1(Y) - G2(Y)                          full-res band (periods ~6-12 px)
  b3  = G1(Yb) - G2(Yb) on the half-res grid     Yb = 2x2 bin of Y; ~ G2 - G4 of Y (periods ~12-25 px)
Grain energy expected at a half-res pixel for band b:
  min(c * k_b * nlf2(Yb), prior_b(ISO, Yb))
  k_b: the frame's own estimate (library method: the 16 px blocks whose mean local range is in the lowest
       quarter, block variance of the band / nlf2(block grey), median);
  prior_b: per-ISO grain table (NR off, R5 II, from strongly defocused frames of an independent session).
The per-frame estimate over-reads on boxes full of texture (no flat blocks); the prior over-reads when the
camera's noise reduction is on; both are upper bounds, so the minimum is the tighter one.
Measure:
  T_b  = E_b - (1 + m) G_b        (texture energy above grain, with a margin m for grain-level error)
  tx   = max(T_2, 0) / T_3          when T_3 >= v G_3 (tx_ok), else NaN
tx is a spectral slope of the texture above grain: defocus removes the finer band before the coarser.
"""

import numpy as np, cv2

NLF_SIGMA = [
    0.567,
    0.681,
    0.846,
    0.975,
    1.051,
    1.048,
    0.992,
    0.918,
    0.817,
    0.801,
    0.795,
    0.793,
    0.576,
    0.446,
    0.338,
    0.231,
]


def nlf2_table():
    t = np.zeros(256)
    for v in range(256):
        u = (v - 8.0) / 16.0
        i = int(np.floor(u))
        f = u - i
        s = NLF_SIGMA[0] if i < 0 else NLF_SIGMA[15] if i >= 15 else (1 - f) * NLF_SIGMA[i] + f * NLF_SIGMA[i + 1]
        t[v] = s * s
    return t


NLF2 = nlf2_table()


def gblur(y, s):
    r = int(np.ceil(3 * s))
    return cv2.GaussianBlur(y, (2 * r + 1, 2 * r + 1), s, borderType=cv2.BORDER_REPLICATE)


def ops(Y):
    """Y float32 (H, W) -> dict(b2 full, Yb half, b3 half, RG half local range)"""
    H, W = Y.shape
    h, w = H // 2, W // 2
    Yb = Y[: 2 * h, : 2 * w].reshape(h, 2, w, 2).mean(axis=(1, 3)).astype(np.float32)
    b2 = gblur(Y, 1.0) - gblur(Y, 2.0)
    b3 = gblur(Yb, 1.0) - gblur(Yb, 2.0)
    b0 = Y - gblur(Y, 0.5)
    k = np.ones((11, 11), np.uint8)
    RG = cv2.dilate(Yb, k, borderType=cv2.BORDER_REPLICATE) - cv2.erode(Yb, k, borderType=cv2.BORDER_REPLICATE)
    return dict(b2=b2, b3=b3, b0=b0, Yb=Yb, RG=RG)


def nlf2_at(g):
    return NLF2[np.clip(np.floor(g + 0.5).astype(int), 0, 255)]


def blocks(o):
    """per 16 px block: grey mean, mean local range, variance of b2 (16x16 full) and b3 (8x8 half)"""
    Yb, RG, b2, b3, b0 = o['Yb'], o['RG'], o['b2'], o['b3'], o['b0']
    nby, nbx = Yb.shape[0] // 8, Yb.shape[1] // 8

    def bh(a):  # half grid 8x8
        return a[: nby * 8, : nbx * 8].reshape(nby, 8, nbx, 8)

    def bf(a):  # full grid 16x16
        return a[: nby * 16, : nbx * 16].reshape(nby, 16, nbx, 16)

    return dict(
        grey=bh(Yb).mean(axis=(1, 3)),
        rg=bh(RG).mean(axis=(1, 3)),
        v2=bf(b2).var(axis=(1, 3)),
        v3=bh(b3).var(axis=(1, 3)),
        v0=bf(b0).var(axis=(1, 3)),
    )


def frame_k(o):
    B = blocks(o)
    rg = B['rg'].ravel()
    if rg.size < 4:
        return np.nan, np.nan, np.nan
    sel = rg <= np.quantile(rg, 0.25)
    s2 = nlf2_at(B['grey'].ravel()[sel])
    return tuple(float(np.median(B[k].ravel()[sel] / s2)) for k in ('v2', 'v3', 'v0'))


class Prior:
    """grain table E[iso][band][grey bin 0..15] (variance), linear in grey between bin centres"""

    def __init__(self, path):
        z = np.load(path)
        self.iso = z['iso'].astype(float)
        self.E = z['E'].copy()
        for i in range(self.E.shape[0]):
            for b in range(self.E.shape[1]):
                v = self.E[i, b]
                ok = np.isfinite(v)
                self.E[i, b] = np.interp(np.arange(16), np.where(ok)[0], v[ok])

    def table(self, iso, band):
        """grey-bin row at this ISO: log-linear in variance between the neighbouring table ISOs, clamped"""
        L = np.log2(self.iso)
        x = np.log2(max(iso, 1.0))
        if x <= L[0]:
            return self.E[0, band]
        if x >= L[-1]:
            return self.E[-1, band]
        j = int(np.searchsorted(L, x)) - 1
        if x == L[j + 1]:
            return self.E[j + 1, band]
        f = (x - L[j]) / (L[j + 1] - L[j])
        return np.exp((1 - f) * np.log(self.E[j, band]) + f * np.log(self.E[j + 1, band]))

    def at(self, iso, band, grey):
        return np.interp(grey, np.arange(16) * 16 + 8.0, self.table(iso, band))


def measure(Y, box, iso, prior=None, m=0.1, v=0.25, use_frame=True, use_prior=True, c=1.25, smax=2.0):
    """box (x0, y0, x1, y1) in Y coordinates. Returns dict of energies and tx.
    smax: grain self-check. The finest band b0 = Y - G0.5 holds little texture once the focus is off, so
    s = clamp(E_b0 / G_b0, 1, smax) scales the grain of b2 and b3 up when the frame has more grain than
    the estimate (a prior that is too low: another body, a hot sensor). On a sharp frame b0 also holds
    texture, s reaches smax, and the grain is over-read by at most smax, which is small against the
    texture energy there. smax = 1 disables it."""
    o = ops(Y)
    x0, y0, x1, y1 = box
    hx0, hy0, hx1, hy1 = x0 // 2, y0 // 2, x1 // 2, y1 // 2
    E2 = float(np.mean(o['b2'][y0:y1, x0:x1] ** 2))
    E3 = float(np.mean(o['b3'][hy0:hy1, hx0:hx1] ** 2))
    E0 = float(np.mean(o['b0'][y0:y1, x0:x1] ** 2))
    g = o['Yb'][hy0:hy1, hx0:hx1]
    k2, k3, k0 = frame_k(o) if use_frame else (np.nan, np.nan, np.nan)
    n = nlf2_at(g)
    inf = np.full(g.shape, np.inf)
    have_p = use_prior and prior is not None and iso > 0
    # c: the lowest-range block selection reads pure grain 10-25 % low (real2 wall O, ISO >= 400), so the
    # frame estimate is scaled by c before it may undercut the prior
    cf = c if have_p else 1.0
    G = []
    for kb, band in ((k2, 0), (k3, 1), (k0, 2)):
        f = cf * kb * n if np.isfinite(kb) else inf
        p = prior.at(iso, band, g) if have_p else inf
        G.append(float(np.mean(np.minimum(f, p))))
    G2, G3, G0 = G
    s = min(max(E0 / G0, 1.0), smax) if np.isfinite(G0) and G0 > 0 else 1.0
    T2 = E2 - (1 + m) * s * G2
    T3 = E3 - (1 + m) * s * G3
    ok = bool(np.isfinite(T3) and T3 >= v * s * G3 and T3 > 0)
    tx = max(T2, 0.0) / T3 if ok else np.nan
    return dict(E2=E2, E3=E3, E0=E0, G2=G2, G3=G3, G0=G0, s=s, k2=k2, k3=k3, tx=tx, tx_ok=int(ok))
