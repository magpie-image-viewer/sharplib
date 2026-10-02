#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the evaluation manifest for the testsel frames.

Joins the box-only frame cache (AF box, ISO, image size, fa4 box features), the testsel map
(user rating, reason, burst), the detector CSV (subject box, fa_s_* features) and the current
model's band computed as the viewer does (field.focus_abs.classify, imported from the Magpie repo).

    python3 tools/make_manifest.py --repo /path/to/magpie --out $MAGPIE_DATA/sharplib_work/frames.csv

The manifest holds one row per single-box frame with a finite fa_hf: path, dir, file, burst,
reason, rating, iso, img_w, img_h, af_box, subj_box, the fa4 features, fa4 p and band.
"""

import argparse, csv, json, math, os, sys
import _paths

SSD = _paths.data()


def num(v, d=float('nan')):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return d
    return v if math.isfinite(v) else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default=_paths.repo_default())
    ap.add_argument('--cache', default=f'{SSD}/testsel_work/box/cache.json')
    ap.add_argument('--map', default=f'{SSD}/testsel/testsel_map.csv')
    ap.add_argument('--det', default=f'{SSD}/testsel_work/det_ncnn32.csv')
    ap.add_argument('--out', default=f'{SSD}/sharplib_work/frames.csv')
    a = ap.parse_args()
    sys.path.insert(0, _paths.repo(a.repo))
    from field import focus_abs

    c = json.load(open(a.cache))
    rows = {}
    for k, r in c.items():
        if r.get('error') or r.get('af_mode') != 'single':
            continue
        path = k.split(':', 1)[1].rsplit(':', 2)[0]
        rows[path] = r
    m = {r['link']: r for r in csv.DictReader(open(a.map))}
    det = {}
    with open(a.det) as f:
        for r in csv.DictReader(f):
            det[(r['dir'], r['file'])] = r
    fields = [
        'path',
        'dir',
        'file',
        'burst',
        'reason',
        'rating',
        'iso',
        'img_w',
        'img_h',
        'af_box',
        'subj_box',
        'fa_tile75',
        'fa_tiles',
        'fa_hf',
        'fa_sn',
        'fa_ob',
        'fa_obn',
        'fa_p_box',
        'fa_band_box',
        'fa_s_conf',
        'fa_s_bb',
        'fa_s_bbn',
        'fa_s_ob25',
        'fa_s_bf25',
        'fa4_p',
        'fa4_band',
    ]
    out = []
    for path, r in sorted(rows.items()):
        mm = m.get(path, {})
        d = det.get((r['dir'], r['file']), {})
        iso = num(r.get('iso'))
        p_box, band_box = focus_abs.classify(
            num(r.get('fa_tile75')),
            int(r.get('fa_tiles') or 0),
            num(r.get('fa_hf')),
            iso,
            num(r.get('fa_ob')),
            int(r.get('fa_obn') or 0),
        )
        p4, band4 = focus_abs.classify(
            num(r.get('fa_tile75')),
            int(r.get('fa_tiles') or 0),
            num(r.get('fa_hf')),
            iso,
            num(r.get('fa_ob')),
            int(r.get('fa_obn') or 0),
            d.get('fa_s_bb'),
            d.get('fa_s_bbn', 0),
            d.get('fa_s_cov'),
            d.get('fa_s_ob25'),
            d.get('fa_s_bf25'),
            d.get('fa_s_conf'),
        )
        out.append(
            dict(
                path=path,
                dir=r['dir'],
                file=r['file'],
                burst=mm.get('burst', ''),
                reason=mm.get('reason', ''),
                rating=mm.get('rating', ''),
                iso=r.get('iso'),
                img_w=r['img_w'],
                img_h=r['img_h'],
                af_box=r.get('af_boxes', ''),
                subj_box=d.get('subj_box', ''),
                fa_tile75=r.get('fa_tile75'),
                fa_tiles=r.get('fa_tiles'),
                fa_hf=r.get('fa_hf'),
                fa_sn=r.get('fa_sn'),
                fa_ob=r.get('fa_ob'),
                fa_obn=r.get('fa_obn'),
                fa_p_box=p_box,
                fa_band_box=band_box,
                fa_s_conf=d.get('fa_s_conf', ''),
                fa_s_bb=d.get('fa_s_bb', ''),
                fa_s_bbn=d.get('fa_s_bbn', ''),
                fa_s_ob25=d.get('fa_s_ob25', ''),
                fa_s_bf25=d.get('fa_s_bf25', ''),
                fa4_p=p4,
                fa4_band=band4,
            )
        )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(out)
    rated = [r for r in out if r['rating']]
    ok = sum(1 for r in rated if (r['fa4_band'] in ('sharp', 'likely')) == (r['rating'] == 'sharp'))
    print(f'{len(out)} single-box frames, {len(rated)} rated, fa4 accuracy {ok / max(1, len(rated)):.3f} -> {a.out}')


if __name__ == '__main__':
    main()
