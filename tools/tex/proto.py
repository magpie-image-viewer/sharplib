#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Prototype texture measures on the real2 crops. Writes a CSV of per-frame values for both boxes."""

import argparse, os, sys
import numpy as np, pandas as pd, cv2

BANDS = ['b0', 'b1', 'b2', 'b3', 'hp']
SIG = [0.5, 1.0, 2.0, 4.0]


def blur(y, s):
    r = int(np.ceil(3 * s))
    return cv2.GaussianBlur(y, (2 * r + 1, 2 * r + 1), s, borderType=cv2.BORDER_REFLECT)


class Prior:
    def __init__(self, path, iso_ratio_51200=None):
        z = np.load(path)
        self.iso = z['iso']
        self.E = z['E']
        # fill missing grey bins by nearest valid bin
        for i in range(self.E.shape[0]):
            for b in range(self.E.shape[1]):
                v = self.E[i, b]
                ok = np.isfinite(v)
                self.E[i, b] = np.interp(np.arange(16), np.where(ok)[0], v[ok])
        self.extra = {}
        if iso_ratio_51200 is not None:
            i = list(self.iso).index(25600)
            r = np.asarray(iso_ratio_51200, float).reshape(-1, 1)
            self.extra[51200] = self.E[i] * r**2

    def table(self, iso):
        if iso in self.extra:
            return self.extra[iso]
        i = int(np.argmin(np.abs(np.log(self.iso) - np.log(iso))))
        return self.E[i]

    def per_pixel(self, iso, grey):
        """expected grain energy per band at each pixel's local grey (linear between bin centres)"""
        T = self.table(iso)
        c = np.arange(16) * 16 + 8.0
        return [np.interp(grey, c, T[b]).astype(np.float32) for b in range(len(BANDS))]


def bands(y):
    g = [y] + [blur(y, s) for s in SIG]
    d = [g[i] - g[i + 1] for i in range(4)] + [y - g[2]]
    return d, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tex', required=True)
    ap.add_argument('--prior', required=True)
    ap.add_argument(
        '--r51200',
        default='2.044,1.880,1.713,1.781,1.935',
        help='per-band grain sigma ratio 51200/25600 (b0,b1,b2,b3,hp), from flat blocks of real2 cat/cutout',
    )
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    P = Prior(a.prior, [float(t) for t in a.r51200.split(',')])
    ix = pd.read_csv(os.path.join(a.tex, 'crops', 'index.csv'))
    rows = []
    for r in ix.itertuples():
        y = cv2.imread(os.path.join(a.tex, 'crops', r.file[:-4] + '.png'), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        d, g = bands(y)
        grey = blur(y, 4.0)
        G = P.per_pixel(r.iso, grey)
        for bn, bs in (('192', r.b192), ('384', r.b384)):
            x0, y0, x1, y1 = [int(t) for t in bs.split(',')]
            sl = (slice(y0, y1), slice(x0, x1))
            row = dict(file=r.file, iso=r.iso, scene=r.scene, focus=r.focus, exclude=r.exclude, box=bn)
            for i, b in enumerate(BANDS):
                e = float(np.mean(d[i][sl] ** 2))
                gg = float(np.mean(G[i][sl]))
                row['E_' + b] = e
                row['G_' + b] = gg
                # kurtosis of the grain-normalised coefficients
                z = d[i][sl] / np.sqrt(G[i][sl])
                m2 = np.mean(z * z)
                row['K_' + b] = float(np.mean(z**4) / m2**2)
            # cross-scale: correlation of |b1| and |b2| local energy
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)


if __name__ == '__main__':
    main()
