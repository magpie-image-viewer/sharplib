#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the realistic-noise ISO ladder from clean low-ISO frames.

For every frame of the clean manifest, the box crop (box capped like the library, plus a 64 px margin,
origin aligned to 16 px so the JPEG 8 x 8 grid matches the camera's) is decoded from the CR3's embedded
JPEG (luma). For each rung, correlated noise is synthesised with the rung's measured noise power
spectrum (noise_model.py), scaled per pixel by the rung's sigma(brightness) minus the clean frame's own
noise (variances subtract), added, rounded, and the crop is re-encoded as a greyscale JPEG with the
camera's own luma quantisation table. Rung "clean" goes through the same encode with no noise, so the
rungs differ only by the noise. The spectrum fed to the synthesiser is pre-compensated once for the
re-encode (calibrated on flat fields) so the output matches the measured spectrum and sigma.

Rungs: clean, 3200, 6400, 12800 (measured) and 25600 (12800 spectrum, sigma x the 6400 -> 12800 ratio).

    python3 tools/ladder/make_ladder.py --frames $MAGPIE_DATA/sharplib_work/hiso/frames_lowiso_clean.csv \
        --model $MAGPIE_DATA/sharplib_work/hiso/A/ladder/noise_model.npz --out $MAGPIE_DATA/sharplib_work/hiso/A/ladder

Writes OUT/rungs/<rung>/<nnn>_<file>.jpg and OUT/ladder.csv with columns
    idx, rung, iso_equiv, jpg, src_path, burst, rating, iso_src, crop_x0, crop_y0, box (x0,y0,x1,y1 in
    crop coordinates), box_full (in frame coordinates)
Measure a rung crop with sharplib.measure_jpeg(open(jpg,'rb').read(), box, iso_equiv) or decode it and
use measure_u8; both see exactly the library's region (box + 32 px margin) inside the crop.
Use --no-jpeg to write lossless PNGs instead of the re-encode (for checking the effect of JPEG).
"""

import argparse, io, os, sys
import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'python'))
import sharplib  # noqa: E402

RUNGS = [('clean', None), ('3200', 3200), ('6400', 6400), ('12800', 12800), ('25600', 25600)]
MAX_BOX, MARGIN = 1200, 64
S = 64


def load_model(path):
    z = np.load(path)
    isos = list(z['iso'])
    centers = 0.5 * (z['bin_lo'] + z['bin_hi'])
    sig = {}
    nps = {}
    for i, iso in enumerate(isos):
        s = z['sigma'][i].copy()
        ok = np.isfinite(s)
        s = np.interp(centers, centers[ok], s[ok])  # fill empty bins with the nearest values
        sig[int(iso)] = s
        p = z['nps'][i].copy()
        # the centre (DC and the first ring) holds residual scene gradient, not noise: flatten it
        f = np.fft.fftshift(np.fft.fftfreq(S))
        fx, fy = np.meshgrid(f, f)
        r = np.hypot(fx, fy)
        ring = (r >= 0.047) & (r < 0.08)
        p[r < 0.047] = p[ring].mean()
        nps[int(iso)] = p / p.mean()
    # 25600: the 12800 spectrum, sigma scaled by the measured 6400 -> 12800 ratio per bin
    sig[25600] = sig[12800] * np.clip(sig[12800] / sig[6400], 1.2, 1.7)
    nps[25600] = nps[12800]
    return centers, sig, nps


def kernel_from_nps(p, size=33):
    """spatial kernel whose power spectrum is p (64 x 64, fftshifted, mean 1), unit output variance"""
    amp = np.sqrt(np.maximum(np.fft.ifftshift(p), 0))
    k = np.real(np.fft.ifft2(amp))
    k = np.fft.fftshift(k)
    c = S // 2
    h = size // 2
    k = k[c - h : c + h + 1, c - h : c + h + 1]
    return k / np.sqrt((k**2).sum())


def conv_fft(x, k):
    H, W = x.shape
    kh, kw = k.shape
    sh, sw = H + kh - 1, W + kw - 1
    F = np.fft.rfft2(x, (sh, sw)) * np.fft.rfft2(k, (sh, sw))
    y = np.fft.irfft2(F, (sh, sw))
    return y[kh // 2 : kh // 2 + H, kw // 2 : kw // 2 + W]


def gblur(x, s):
    r = int(np.ceil(3 * s))
    t = np.arange(-r, r + 1)
    g = np.exp(-0.5 * (t / s) ** 2)
    g /= g.sum()
    p = np.pad(x, r, mode='edge')
    return conv_fft(p, np.outer(g, g))[r:-r, r:-r]


def encode(y, qt, jpeg=True):
    im = Image.fromarray(y, 'L')
    b = io.BytesIO()
    if jpeg:
        im.save(b, 'JPEG', qtables=[qt], subsampling=0)
    else:
        im.save(b, 'PNG', compress_level=1)
    return b.getvalue()


def decode(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert('L'))


def flat_stats(y):
    """sigma and radial-free NPS of 64 px patches of a flat synthetic field (plane removed)"""
    H, W = y.shape
    P = (
        y[: H // S * S, : W // S * S]
        .astype(np.float64)
        .reshape(H // S, S, W // S, S)
        .transpose(0, 2, 1, 3)
        .reshape(-1, S * S)
    )
    yy, xx = np.mgrid[0:S, 0:S]
    A = np.stack([np.ones(S * S), xx.ravel(), yy.ravel()], 1)
    R = (P - (P @ np.linalg.pinv(A).T) @ A.T).reshape(-1, S, S)
    han = np.outer(np.hanning(S), np.hanning(S))
    ps = np.fft.fftshift((np.abs(np.fft.fft2(R * han)) ** 2).mean(0))
    return float(R.std()), ps / ps.mean()


def calibrate(nps, sig, centers, qt, rng, jpeg):
    """one pre-compensation step per rung: flat fields at mid grey, noise added, encoded, re-measured.
    Returns (input nps, sigma gain) such that the encoded output matches the target nps and sigma."""
    out = {}
    for iso in (3200, 6400, 12800, 25600):
        target = nps[iso]
        pin = target.copy()
        gain = 1.0
        for it in range(2):
            k = kernel_from_nps(pin)
            got_s, got_p = [], []
            for level in (60, 110, 160):
                s_t = float(np.interp(level, centers, sig[iso]))
                n = conv_fft(rng.standard_normal((512, 512)), k) * s_t * gain
                y = np.clip(np.round(level + n), 0, 255).astype(np.uint8)
                s, p = flat_stats(decode(encode(y, qt, jpeg)))
                got_s.append(s / s_t)
                got_p.append(p)
            ratio_s = float(np.mean(got_s))
            p_got = np.mean(got_p, 0)
            if it == 0:
                corr = np.clip(target / np.maximum(p_got, 1e-6), 0.25, 4.0)
                pin = pin * corr
                pin /= pin.mean()
                gain = gain / ratio_s
        out[iso] = (pin, gain, ratio_s)
        print(f'calibration {iso}: sigma out/target after compensation {ratio_s:.3f}, gain {gain:.3f}', flush=True)
    return out


def camera_qtable(path):
    _, _, jb = sharplib.cr3_jpeg(path)
    im = Image.open(io.BytesIO(jb))
    return list(im.quantization[0])


def luma_crop(path, R):
    _, _, jb = sharplib.cr3_jpeg(path)
    im = Image.open(io.BytesIO(jb))
    im.draft('L', im.size)
    return np.asarray(im.convert('L').crop(tuple(R)))


def capped_box(box, W, H):
    x0, y0, x1, y1 = box
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    x0 = max(x0, cx - MAX_BOX / 2)
    x1 = min(x1, cx + MAX_BOX / 2)
    y0 = max(y0, cy - MAX_BOX / 2)
    y1 = min(y1, cy + MAX_BOX / 2)
    return [int(round(v)) for v in (x0, y0, x1, y1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--box-col', default='af_box')
    ap.add_argument('--no-jpeg', action='store_true')
    ap.add_argument('--seed', type=int, default=12345)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    d = pd.read_csv(a.frames, dtype={'rating': str})
    if a.limit:
        d = d.head(a.limit)
    centers, sig, nps = load_model(a.model)
    qt = camera_qtable(d.path.iloc[0])
    rng = np.random.default_rng(a.seed)
    cal = calibrate(nps, sig, centers, qt, rng, not a.no_jpeg)
    kern = {iso: (kernel_from_nps(cal[iso][0]), cal[iso][1]) for iso in cal}
    ext = 'jpg' if not a.no_jpeg else 'png'
    rows = []
    for idx, r in enumerate(d.itertuples()):
        box = [int(float(v)) for v in str(getattr(r, a.box_col.replace('-', '_'))).replace(',', ' ').split()]
        W, H = int(r.img_w), int(r.img_h)
        b = capped_box(box, W, H)
        R = [
            max(0, b[0] - MARGIN) // 16 * 16,
            max(0, b[1] - MARGIN) // 16 * 16,
            min(W, b[2] + MARGIN),
            min(H, b[3] + MARGIN),
        ]
        y = luma_crop(r.path, R).astype(np.float64)
        lum = gblur(y, 2.0)
        iso_src = int(r.iso)
        s_clean = np.interp(lum, centers, sig[800])
        bc = [b[0] - R[0], b[1] - R[1], b[2] - R[0], b[3] - R[1]]
        for name, iso in RUNGS:
            fr = np.random.default_rng([a.seed, idx, iso or 0])
            if iso is None:
                out = np.clip(np.round(y), 0, 255).astype(np.uint8)
                iso_eq = iso_src
            else:
                k, gain = kern[iso]
                s_t = np.interp(lum, centers, sig[iso])
                s_add = np.sqrt(np.maximum(s_t**2 - s_clean**2, 0.0)) * gain
                n = conv_fft(fr.standard_normal(y.shape), k)
                out = np.clip(np.round(y + n * s_add), 0, 255).astype(np.uint8)
                iso_eq = iso
            dd = os.path.join(a.out, 'rungs', name)
            os.makedirs(dd, exist_ok=True)
            fn = os.path.join(dd, f'{idx:03d}_{os.path.splitext(r.file)[0]}.{ext}')
            with open(fn, 'wb') as fh:
                fh.write(encode(out, qt, not a.no_jpeg))
            rows.append(
                dict(
                    idx=idx,
                    rung=name,
                    iso_equiv=iso_eq,
                    jpg=fn,
                    src_path=r.path,
                    burst=r.burst,
                    rating=r.rating,
                    iso_src=iso_src,
                    crop_x0=R[0],
                    crop_y0=R[1],
                    box=','.join(map(str, bc)),
                    box_full=','.join(map(str, b)),
                )
            )
        if idx % 20 == 0:
            print(f'{idx}/{len(d)}', flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, 'ladder.csv'), index=False)
    print('wrote', os.path.join(a.out, 'ladder.csv'))


if __name__ == '__main__':
    main()
