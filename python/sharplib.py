# SPDX-License-Identifier: GPL-3.0-or-later
"""ctypes binding to libsharp (see ../include/sharp.h). No dependencies beyond the standard
library; numpy arrays are accepted where an image is expected but numpy is not required.

    import sharplib
    f = sharplib.measure_cr3(path, (x0, y0, x1, y1), iso)     # -> Features (dict-like)
    f = sharplib.measure_u8(gray_uint8_2d_array, box, iso)     # numpy array or any buffer
    sharplib.set_isa('avx2'); sharplib.get_isa()               # force / read the SIMD path
    sharplib.measure_cr3_batch(paths, boxes, isos, threads=0)  # thread pool inside the library
    f, d = sharplib.measure_debug_u8(gray, box, iso)           # what the library saw (needs numpy)
    sf = sharplib.measure_mask_u8(gray, mask, iso)             # Subject mode: features on a subject mask
    sf, sx, tiles = sharplib.measure_mask_ex_u8(gray, mask, iso)  # ... with occluder rejection
    s, m = sharplib.subject_rgb(rgb, box, seed=None)           # CPU subject finder (seeded with a mask)
    s, m, how = sharplib.subject_rgb_hybrid(rgb, box, seed, cam) # seeded finder checked against a camera mask
    r = sharplib.raw_lum_features(bayer_u16, 'RGGB', black4, ob_var4, iso)  # RAW fine-detail features

The library is looked up in SHARP_LIB (a full path), then next to this file, in ../build,
../build/Release, and on the system path.
"""

import ctypes, ctypes.util, math, os, sys

_FIELDS = [
    ('version', ctypes.c_int),
    ('crop_w', ctypes.c_int),
    ('crop_h', ctypes.c_int),
    ('box', ctypes.c_int * 4),
    ('noise_sigma', ctypes.c_float),
    ('es_q50', ctypes.c_float),
    ('es_q75', ctypes.c_float),
    ('es_max', ctypes.c_float),
    ('tiles', ctypes.c_int),
    ('tiles_total', ctypes.c_int),
    ('edge_px', ctypes.c_int),
    ('hf_snr', ctypes.c_float),
    ('hp_snr', ctypes.c_float),
    ('band_energy', ctypes.c_float),
    ('hp_energy', ctypes.c_float),
    ('ob_med', ctypes.c_float),
    ('ob_q25', ctypes.c_float),
    ('ob_q75', ctypes.c_float),
    ('ob_n', ctypes.c_int),
    ('ob_cand', ctypes.c_int),
    ('p_sharp', ctypes.c_float),
    ('level', ctypes.c_int),
    ('ms', ctypes.c_float),
    ('noise_ref', ctypes.c_float),
    ('es_n50', ctypes.c_float),
    ('es_n75', ctypes.c_float),
    ('tiles_n', ctypes.c_int),
    ('hf_n', ctypes.c_float),
    ('hp_n', ctypes.c_float),
    ('es_c50', ctypes.c_float),
    ('es_c75', ctypes.c_float),
    ('tiles_c', ctypes.c_int),
    ('tx', ctypes.c_float),
    ('tx_ok', ctypes.c_int),
    ('tx_s', ctypes.c_float),
    ('p_tex', ctypes.c_float),
]
MODEL_LEGACY, MODEL_NOISE_ROBUST, MODEL_CONTRAST = 0, 1, 2
DEBUG_VERSION = 3  # SHARP_DEBUG_VERSION the Debug structure below matches (the version field of sharp_debug)
BANDS = ('nodata', 'soft', 'unsure', 'likely', 'sharp', 'noedge', 'wrongpart')
ISAS = {'scalar': 0, 'avx2': 1, 'avx512': 2, 'neon': 3}
ERRORS = {  # ic_status codes (imgcore); sharp_last_error() has the exact message of the last failure
    0: 'ok',
    -1: 'bad argument',
    -2: 'out of memory',
    -3: 'too small to measure',
    -4: 'file read failed',
    -5: 'not in the expected format (a CR3 with an embedded JPEG)',
    -6: 'decode failed (JPEG, or an HDR PQ CR3 whose embedded images are HEVC)',
    -7: 'internal error',
}
IC_U8, IC_U16, IC_F32 = 1, 2, 3
IC_GREY, IC_RGB8, IC_CFA_RGGB = 1, 2, 3
ABI = 4  # sharp_abi_version() this binding needs


class Features(ctypes.Structure):
    _fields_ = _FIELDS

    def as_dict(self):
        d = {}
        for name, _ in _FIELDS:
            v = getattr(self, name)
            d[name] = tuple(v) if name == 'box' else v
        d['band'] = self.level  # the ABI 3 name of the field
        d['band_name'] = BANDS[self.level] if 0 <= self.level < len(BANDS) else '?'
        return d

    def __repr__(self):
        return 'Features(%s)' % ', '.join('%s=%r' % kv for kv in self.as_dict().items())


class Model(ctypes.Structure):
    _fields_ = [
        ('b0', ctypes.c_float),
        ('b_es', ctypes.c_float),
        ('b_hf', ctypes.c_float),
        ('b_hp', ctypes.c_float),
        ('b_ob', ctypes.c_float),
        ('b_iso', ctypes.c_float),
        ('ob_missing', ctypes.c_float),
        ('t_sharp', ctypes.c_float),
        ('t_likely', ctypes.c_float),
        ('t_unsure', ctypes.c_float),
        ('ob_soft', ctypes.c_float),
        ('ob_min_n', ctypes.c_int),
        ('kind', ctypes.c_int),
        ('b_es2', ctypes.c_float),
    ]

    def as_dict(self):
        return {n: getattr(self, n) for n, _ in self._fields_}


class DebugTile(ctypes.Structure):
    _fields_ = [
        ('offset', ctypes.c_int),
        ('x0', ctypes.c_int),
        ('y0', ctypes.c_int),
        ('x1', ctypes.c_int),
        ('y1', ctypes.c_int),
        ('cand_c', ctypes.c_int),
        ('cand_n', ctypes.c_int),
        ('es_c', ctypes.c_float),
        ('es_n', ctypes.c_float),
    ]


class DebugPoint(ctypes.Structure):
    _fields_ = [
        ('x', ctypes.c_float),
        ('y', ctypes.c_float),
        ('sigma', ctypes.c_float),
        ('weight', ctypes.c_float),
        ('ratio', ctypes.c_float),
        ('amp', ctypes.c_float),
        ('pass_', ctypes.c_int),
    ]


class Debug(ctypes.Structure):
    """sharp_debug (include/sharp.h): buffers owned by the library, released by sharp_debug_free"""

    _P = ctypes.POINTER
    _fields_ = [
        ('version', ctypes.c_int),
        ('isa', ctypes.c_int),
        ('x0', ctypes.c_int),
        ('y0', ctypes.c_int),
        ('w', ctypes.c_int),
        ('h', ctypes.c_int),
        ('box', ctypes.c_int * 4),
        ('crop', _P(ctypes.c_float)),
        ('noise_ref', ctypes.c_float),
        ('noise_sigma', ctypes.c_float),
        ('grain_energy', ctypes.c_float * 5),
        ('grain_measured', ctypes.c_float * 5),
        ('grain_limit', ctypes.c_float * 5),
        ('block', ctypes.c_int),
        ('blocks_x', ctypes.c_int),
        ('blocks_y', ctypes.c_int),
        ('block_sigma', _P(ctypes.c_float)),
        ('block_range', _P(ctypes.c_float)),
        ('block_grey', _P(ctypes.c_float)),
        ('block_used', _P(ctypes.c_uint8)),
        ('block_range_thr', ctypes.c_float),
        ('grain_w', ctypes.c_int),
        ('grain_h', ctypes.c_int),
        ('grain_sigma', _P(ctypes.c_float)),
        ('tile', ctypes.c_int),
        ('cell', ctypes.c_int),
        ('n_off', ctypes.c_int),
        ('offsets', ctypes.c_int * 8),
        ('es_c50_off', ctypes.c_float * 8),
        ('es_n50_off', ctypes.c_float * 8),
        ('tiles_c_off', ctypes.c_int * 8),
        ('tiles_n_off', ctypes.c_int * 8),
        ('n_tiles', ctypes.c_int),
        ('tiles', _P(DebugTile)),
        ('edge_c', _P(ctypes.c_uint8)),
        ('edge_n', _P(ctypes.c_uint8)),
        ('n_points', ctypes.c_int),
        ('points', _P(DebugPoint)),
        ('ob_amin', ctypes.c_float),
        ('ob_rstep', ctypes.c_float),
        ('tex_energy', ctypes.c_float * 3),
        ('tex_grain', ctypes.c_float * 3),
        ('tex_fallback', ctypes.c_int),
        ('model', Model),
        ('iso', ctypes.c_float),
        ('z', ctypes.c_float),
        ('t_b0', ctypes.c_float),
        ('t_es', ctypes.c_float),
        ('t_es2', ctypes.c_float),
        ('t_hf', ctypes.c_float),
        ('t_hp', ctypes.c_float),
        ('t_ob', ctypes.c_float),
        ('t_iso', ctypes.c_float),
        ('ob_imputed', ctypes.c_int),
        ('es', ctypes.c_float),
        ('es2', ctypes.c_float),
        ('hf', ctypes.c_float),
        ('hp', ctypes.c_float),
        ('features', Features),
        # debug version 3
        ('n_grid', ctypes.c_int),
        ('grid_x', ctypes.c_int * 16),
        ('grid_y', ctypes.c_int * 16),
        ('grid_es_c50', ctypes.c_float * 16),
        ('grid_es_n50', ctypes.c_float * 16),
        ('grid_tiles_c', ctypes.c_int * 16),
        ('grid_tiles_n', ctypes.c_int * 16),
    ]


class SubjectFeatures(ctypes.Structure):
    """sharp_subject_features (include/sharp.h): mask-aware features of sharp_measure_mask_u8"""

    _fields_ = [
        ('es_c50_best', ctypes.c_float),
        ('es_n50_best', ctypes.c_float),
        ('ob_q25_best', ctypes.c_float),
        ('es_c50_all', ctypes.c_float),
        ('es_n50_all', ctypes.c_float),
        ('ob_q25_all', ctypes.c_float),
        ('tiles_q', ctypes.c_int),
        ('tiles_total', ctypes.c_int),
        ('zone', ctypes.c_int * 4),
        ('ms', ctypes.c_float),
    ]

    def as_dict(self):
        return {n: (tuple(getattr(self, n)) if n == 'zone' else getattr(self, n)) for n, _ in self._fields_}

    def __repr__(self):
        return 'SubjectFeatures(%s)' % ', '.join('%s=%r' % kv for kv in self.as_dict().items())


class SubjectFeaturesEx(ctypes.Structure):
    """sharp_subject_features_ex (include/sharp.h): occluder rejection of sharp_measure_mask_ex_u8"""

    _fields_ = [
        ('es_c50_all_raw', ctypes.c_float),
        ('es_n50_all_raw', ctypes.c_float),
        ('ob_q25_all_raw', ctypes.c_float),
        ('tiles_q_raw', ctypes.c_int),
        ('tiles_measured', ctypes.c_int),
        ('tiles_rejected', ctypes.c_int),
        ('n_tiles', ctypes.c_int),
        ('reject_ms', ctypes.c_float),
        ('reserved', ctypes.c_int * 8),
    ]

    def as_dict(self):
        return {n: getattr(self, n) for n, _ in self._fields_ if n != 'reserved'}


class MaskTile(ctypes.Structure):
    """sharp_mask_tile (include/sharp.h): one tile of sharp_measure_mask_ex_u8"""

    _fields_ = [
        ('grid', ctypes.c_int),
        ('box', ctypes.c_int * 4),
        ('es_c', ctypes.c_float),
        ('es_n', ctypes.c_float),
        ('cover', ctypes.c_float),
        ('occ_frac', ctypes.c_float),
        ('rejected', ctypes.c_int),
    ]


MASK_REJECT, MASK_KEEP_ALL = 1, 2  # SHARP_MASK_REJECT, SHARP_MASK_KEEP_ALL


class Subject(ctypes.Structure):
    """sharp_subject (include/sharp.h): result of the subject finder"""

    _fields_ = [('box', ctypes.c_int * 4), ('conf', ctypes.c_float), ('area', ctypes.c_int), ('ms', ctypes.c_float)]

    def as_dict(self):
        return {'box': tuple(self.box), 'conf': self.conf, 'area': self.area, 'ms': self.ms}


class RawNoise(ctypes.Structure):
    _fields_ = [('n', ctypes.c_int), ('iso', ctypes.POINTER(ctypes.c_double)), ('a', ctypes.POINTER(ctypes.c_double))]


_RAWFEAT = (
    [('version', ctypes.c_int), ('width', ctypes.c_int), ('height', ctypes.c_int)]
    + [
        (n, ctypes.c_double)
        for n in ('lum_r2post', 'lum_z2_log10', 'z_b2', 'z_ref', 's_b2', 's_ref', 'r2', 'n_b2', 'n_ref')
    ]
    + [
        ('mean', ctypes.c_double * 4),
        ('noise', ctypes.c_double * 4),
        ('a', ctypes.c_double),
        ('w2', ctypes.c_double),
        ('fft_ms', ctypes.c_double),
        ('total_ms', ctypes.c_double),
        ('reserved', ctypes.c_double * 8),
    ]
)
_NOISE_FRAME = (
    [
        ('version', ctypes.c_int),
        ('status', ctypes.c_int),
        ('n_tiles', ctypes.c_int),
        ('n_bins', ctypes.c_int),
    ]
    + [(n, ctypes.c_double) for n in ('a', 'a_se', 'resid', 'contam', 'b_g', 'm_lo', 'm_hi', 'total_ms')]
    + [('reserved', ctypes.c_double * 4)]
)
NOISE_FRAME_VERSION = 1  # SHARP_NOISE_FRAME_VERSION
RAWFEAT_VERSION = 1  # SHARP_RAWFEAT_VERSION the RawFeat structure below matches (the version field of the struct)
CFAS = {'RGGB': 0, 'GRBG': 1, 'GBRG': 2, 'BGGR': 3}


class RawFeat(ctypes.Structure):
    """sharp_rawfeat: RAW luminance features of one Bayer window (planes R, G1, G2, B)"""

    _fields_ = _RAWFEAT

    def as_dict(self):
        return {
            n: (tuple(getattr(self, n)) if n in ('mean', 'noise') else getattr(self, n))
            for n, _ in _RAWFEAT
            if n != 'reserved'
        }

    def __repr__(self):
        return 'RawFeat(%s)' % ', '.join('%s=%s' % kv for kv in self.as_dict().items())


class NoiseFrame(ctypes.Structure):
    """sharp_noise_frame: the per-frame noise slope a of one band (Frame Noise); a is NaN unless status is 0"""

    _fields_ = _NOISE_FRAME

    def as_dict(self):
        return {n: getattr(self, n) for n, _ in _NOISE_FRAME if n != 'reserved'}

    def __repr__(self):
        return 'NoiseFrame(%s)' % ', '.join('%s=%s' % kv for kv in self.as_dict().items())


_RAWSTEEP = [
    ('version', ctypes.c_int),
    ('rho', ctypes.c_double),
    ('rho2', ctypes.c_double),
    ('sigma_eq', ctypes.c_double),
    ('q_f', ctypes.c_double),
    ('q_c', ctypes.c_double),
    ('q_naive_f', ctypes.c_double),
    ('q_naive_c', ctypes.c_double),
    ('sigma_naive', ctypes.c_double),
    ('n_points', ctypes.c_int),
    ('total_ms', ctypes.c_double),
]
RAWSTEEP_VERSION = 1


class RawSteep(ctypes.Structure):
    """sharp_rawsteep: Split-Green Steepness features"""

    _fields_ = _RAWSTEEP

    def as_dict(self):
        return {n: getattr(self, n) for n, _ in _RAWSTEEP}

    def __repr__(self):
        return 'RawSteep(%s)' % ', '.join('%s=%s' % kv for kv in self.as_dict().items())


_RAW_GATED_CROSS = [
    ('version', ctypes.c_int),
    ('width', ctypes.c_int),
    ('height', ctypes.c_int),
    ('lum_r2post', ctypes.c_double),
    ('lum_z2_log10', ctypes.c_double),
    ('z_b2', ctypes.c_double),
    ('z_ref', ctypes.c_double),
    ('s_b2', ctypes.c_double),
    ('s_ref', ctypes.c_double),
    ('r2', ctypes.c_double),
    ('n_b2', ctypes.c_double),
    ('n_ref', ctypes.c_double),
    ('gamma', ctypes.c_double),
    ('mask_px', ctypes.c_int),
    ('fallback', ctypes.c_int),
    ('mean', ctypes.c_double * 4),
    ('noise', ctypes.c_double * 4),
    ('a', ctypes.c_double),
    ('w2', ctypes.c_double),
    ('w4', ctypes.c_double),
    ('fft_ms', ctypes.c_double),
    ('total_ms', ctypes.c_double),
    ('reserved', ctypes.c_double * 8),
]
RAW_GATED_CROSS_VERSION = 1


class RawGatedCross(ctypes.Structure):
    """sharp_raw_gated_cross: RAW Edge Gated Cross (Spike S2) features"""

    _fields_ = _RAW_GATED_CROSS

    def as_dict(self):
        return {
            n: (tuple(getattr(self, n)) if n in ('mean', 'noise') else getattr(self, n))
            for n, _ in _RAW_GATED_CROSS
            if n != 'reserved'
        }

    def __repr__(self):
        return 'RawGatedCross(%s)' % ', '.join('%s=%s' % kv for kv in self.as_dict().items())


_DN_PARAMS = [
    ('est', ctypes.c_int),
    ('gain', ctypes.c_int),
    ('mono', ctypes.c_int),
    ('smooth', ctypes.c_int),
    ('calib', ctypes.c_int),
    ('dc', ctypes.c_int),
    ('sectors', ctypes.c_int),
    ('reserved_i', ctypes.c_int * 5),
    ('k_sig', ctypes.c_double),
    ('nscale', ctypes.c_double),
    ('taper', ctypes.c_double),
    ('wmin', ctypes.c_double),
    ('reserved_d', ctypes.c_double * 4),
]
DENOISE_VERSION = 1  # SHARP_DENOISE_VERSION the structures below match
DN_EST = {'grb': 0, 'g1g2': 1, 'max': 2, 'psub': 3}
DN_GAIN = {'model': 0, 'emp': 1, 'mix': 2, 'one': 3, 'id': 4}


class DnParams(ctypes.Structure):
    """sharp_dn_params: parameters of the RAW denoiser"""

    _fields_ = _DN_PARAMS


_DN_INFO = [
    ('version', ctypes.c_int),
    ('width', ctypes.c_int),
    ('height', ctypes.c_int),
    ('tiles_x', ctypes.c_int),
    ('tiles_y', ctypes.c_int),
    ('threads', ctypes.c_int),
    ('kappa', ctypes.c_double),
    ('kappa_used', ctypes.c_double),
    ('ring_p', ctypes.c_double * 16),
    ('ring_c', ctypes.c_double * 16),
    ('ring_c12', ctypes.c_double * 16),
    ('ring_w', ctypes.c_double * 16),
    ('a', ctypes.c_double),
    ('stats_ms', ctypes.c_double),
    ('filter_ms', ctypes.c_double),
    ('total_ms', ctypes.c_double),
    ('reserved', ctypes.c_double * 8),
]


class DnInfo(ctypes.Structure):
    """sharp_dn_info: diagnostics of one denoiser call"""

    _fields_ = _DN_INFO

    def as_dict(self):
        return {
            n: (list(getattr(self, n)) if n.startswith('ring_') else getattr(self, n))
            for n, _ in _DN_INFO
            if n != 'reserved'
        }


class Blob(ctypes.Structure):
    """sharp_blob (include/sharp/cr3.h): the embedded JPEG of a CR3; `data` points at `size` bytes"""

    _fields_ = [('data', ctypes.c_void_p), ('size', ctypes.c_size_t), ('offset', ctypes.c_int64)]


class ICBox(ctypes.Structure):
    """imgcore's ic_box: half-open, (x0, y0) inclusive to (x1, y1) exclusive"""

    _fields_ = [('x0', ctypes.c_int32), ('y0', ctypes.c_int32), ('x1', ctypes.c_int32), ('y1', ctypes.c_int32)]


class ICImage(ctypes.Structure):
    """imgcore's ic_image: a view of caller memory; stride in elements, negative for bottom-up rows"""

    _fields_ = [
        ('data', ctypes.c_void_p),
        ('width', ctypes.c_int32),
        ('height', ctypes.c_int32),
        ('stride', ctypes.c_ssize_t),
        ('pixel', ctypes.c_int32),
        ('layout', ctypes.c_int32),
    ]


class SharpEyeResult(ctypes.Structure):
    _fields_ = [
        ('x', ctypes.c_float),
        ('y', ctypes.c_float),
        ('radius', ctypes.c_float),
        ('score', ctypes.c_float),
        ('glint_x', ctypes.c_float),
        ('glint_y', ctypes.c_float),
        ('has_glint', ctypes.c_int),
        ('contrast', ctypes.c_float),
    ]

    def as_dict(self):
        return {n: getattr(self, n) for n, _ in self._fields_}

    def __repr__(self):
        return 'SharpEyeResult(%s)' % ', '.join('%s=%r' % kv for kv in self.as_dict().items())


class SharpHeadStepResult(ctypes.Structure):
    _fields_ = [
        ('dx', ctypes.c_float),
        ('dy', ctypes.c_float),
        ('dtheta', ctypes.c_float),
        ('dscale', ctypes.c_float),
        ('eye_x', ctypes.c_float),
        ('eye_y', ctypes.c_float),
        ('lk_residual', ctypes.c_float),
        ('eye_score', ctypes.c_float),
        ('is_occluded', ctypes.c_int),
    ]

    def as_dict(self):
        return {n: getattr(self, n) for n, _ in self._fields_}

    def __repr__(self):
        return 'SharpHeadStepResult(%s)' % ', '.join('%s=%r' % kv for kv in self.as_dict().items())


class SharpPatchSaliencyResult(ctypes.Structure):
    _fields_ = [
        ('min_eigenvalue', ctypes.c_float),
        ('trace', ctypes.c_float),
        ('rms_contrast', ctypes.c_float),
        ('is_trackable', ctypes.c_int),
    ]

    def as_dict(self):
        return {n: getattr(self, n) for n, _ in self._fields_}

    def __repr__(self):
        return 'SharpPatchSaliencyResult(%s)' % ', '.join('%s=%r' % kv for kv in self.as_dict().items())


class SharpPatchStepResult(ctypes.Structure):
    _fields_ = [
        ('dx', ctypes.c_float),
        ('dy', ctypes.c_float),
        ('ncc', ctypes.c_float),
        ('psr', ctypes.c_float),
        ('fb_error', ctypes.c_float),
        ('is_valid', ctypes.c_int),
    ]

    def as_dict(self):
        return {n: getattr(self, n) for n, _ in self._fields_}

    def __repr__(self):
        return 'SharpPatchStepResult(%s)' % ', '.join('%s=%r' % kv for kv in self.as_dict().items())


class SharpFusionInput(ctypes.Structure):
    _fields_ = [
        ('sn_ref', ctypes.c_double),
        ('fa_p', ctypes.c_double),
        ('fa_tile75', ctypes.c_double),
        ('x_E', ctypes.c_double),
        ('es_n50', ctypes.c_double),
        ('tdf', ctypes.c_double),
        ('tdm', ctypes.c_double),
        ('airy', ctypes.c_double),
        ('box_src', ctypes.c_int32),
        ('reserved', ctypes.c_int32),
    ]

    def as_dict(self):
        return {n: getattr(self, n) for n, _ in self._fields_ if n != 'reserved'}

    def __repr__(self):
        return 'SharpFusionInput(%s)' % ', '.join('%s=%r' % kv for kv in self.as_dict().items())


class SharpFusionResult(ctypes.Structure):
    _fields_ = [
        ('model', ctypes.c_int32),
        ('score', ctypes.c_double),
        ('level', ctypes.c_int32),
        ('capped', ctypes.c_int32),
        ('u_hat', ctypes.c_double),
        ('u_abs', ctypes.c_double),
        ('u_lim', ctypes.c_double),
        ('e', ctypes.c_double),
        ('p_blur3', ctypes.c_double),
        ('logit', ctypes.c_double),
        ('c_term', ctypes.c_double),
    ]

    def as_dict(self):
        return {n: getattr(self, n) for n, _ in self._fields_}

    def __repr__(self):
        return 'SharpFusionResult(%s)' % ', '.join('%s=%r' % kv for kv in self.as_dict().items())


class SharpFusionUser(ctypes.Structure):
    _fields_ = [
        ('b', ctypes.c_double * 4),
        ('w_inputs', ctypes.c_double * 6),
        ('c_shift', ctypes.c_double),
        ('n_scale', ctypes.c_double),
        ('h_scale', ctypes.c_double),
    ]

    def as_dict(self):
        return {
            'b': tuple(self.b),
            'w_inputs': tuple(self.w_inputs),
            'c_shift': self.c_shift,
            'n_scale': self.n_scale,
            'h_scale': self.h_scale,
        }

    def __repr__(self):
        return 'SharpFusionUser(%s)' % ', '.join('%s=%r' % kv for kv in self.as_dict().items())


class SharpFusionBurstCache(ctypes.Structure):
    _fields_ = [
        ('count', ctypes.c_int32),
        ('main_count', ctypes.c_int32),
        ('max_reg', ctypes.c_double),
        ('med', ctypes.c_double * 12),
        ('w_base', ctypes.c_double * 12),
        ('internal', ctypes.c_void_p),
    ]


# the ids of sharp_struct_size and the structures they size; load() compares them with the classes above
_STRUCT_IDS = (
    (1, 'Features'),
    (2, 'Debug'),
    (3, 'SubjectFeaturesEx'),
    (4, 'DnParams'),
    (12, 'Model'),
    (13, 'DebugTile'),
    (14, 'DebugPoint'),
    (15, 'SubjectFeatures'),
    (16, 'MaskTile'),
    (17, 'Subject'),
    (18, 'Blob'),
    (19, 'RawNoise'),
    (20, 'RawFeat'),
    (21, 'DnInfo'),
    (34, 'NoiseFrame'),
    (35, 'SharpEyeResult'),
    (36, 'SharpHeadStepResult'),
    (37, 'SharpPatchSaliencyResult'),
    (38, 'SharpPatchStepResult'),
    (50, 'SharpFusionInput'),
    (51, 'SharpFusionResult'),
    (52, 'SharpFusionUser'),
)


class SharpError(RuntimeError):
    """a failed call; .rc is the ic_status, the text is sharp_last_error()"""

    rc = None


def _candidates():
    here = os.path.dirname(os.path.abspath(__file__))
    names = ['sharp.dll', 'libsharp.dll'] if sys.platform == 'win32' else ['libsharp.so', 'libsharp.dylib']
    if os.environ.get('SHARP_LIB'):
        yield os.environ['SHARP_LIB']
    for d in (here, os.path.join(here, '..', 'build'), os.path.join(here, '..', 'build', 'Release')):
        for n in names:
            yield os.path.join(d, n)
    p = ctypes.util.find_library('sharp')
    if p:
        yield p


_lib = None


def _bind(lib, name, argtypes, restype=ctypes.c_int32):
    """set the signature of an export the library may not have (a missing one is skipped)"""
    fn = getattr(lib, name, None)
    if fn is not None:
        fn.argtypes = argtypes
        fn.restype = restype


def load():
    """the ctypes library handle (loaded on first use); needs sharp_abi_version() == 4 and the structure sizes of
    this module's classes"""
    global _lib
    if _lib is not None:
        return _lib
    err = None
    for p in _candidates():
        try:
            lib = ctypes.CDLL(p)
            lib.sharp_abi_version.restype = ctypes.c_int32
            if lib.sharp_abi_version() != ABI:
                raise OSError('%s is libsharp ABI %d, this binding needs %d' % (p, lib.sharp_abi_version(), ABI))
            lib.sharp_struct_size.argtypes = [ctypes.c_int32]
            lib.sharp_struct_size.restype = ctypes.c_int32
            for sid, name in _STRUCT_IDS:
                want = ctypes.sizeof(globals()[name])
                if lib.sharp_struct_size(sid) != want:
                    raise OSError(
                        '%s: sizeof(%s) is %d, this binding has %d' % (p, name, lib.sharp_struct_size(sid), want)
                    )
            break
        except (OSError, AttributeError) as e:
            err = e
    else:
        raise SharpError('libsharp not found (set SHARP_LIB); last error: %s' % err)
    P, i32, f32, f64 = ctypes.POINTER, ctypes.c_int32, ctypes.c_float, ctypes.c_double
    img, box, vp = P(ICImage), P(ICBox), ctypes.c_void_p
    d4 = f64 * 4
    lib.sharp_last_error.restype = ctypes.c_char_p
    lib.sharp_last_error.argtypes = []
    lib.sharp_isa_name.restype = ctypes.c_char_p
    lib.sharp_isa_name.argtypes = [i32]
    _bind(lib, 'sharp_isa_available', [i32, P(i32)])
    _bind(lib, 'sharp_get_isa', [P(i32)])
    _bind(lib, 'sharp_set_isa', [i32, P(i32)])
    _bind(lib, 'sharp_profile_ms', [P(f64), i32])
    for n in ('default', 'legacy', 'get'):
        _bind(lib, 'sharp_model_' + n, [P(Model)])
    _bind(lib, 'sharp_model_set', [P(Model)])
    _bind(lib, 'sharp_classify', [P(Features), f32])
    lib.sharp_level_name.restype = ctypes.c_char_p
    lib.sharp_level_name.argtypes = [i32]
    _bind(lib, 'sharp_measure', [img, box, f32, P(Features)])
    _bind(lib, 'sharp_measure_jpeg', [ctypes.c_char_p, ctypes.c_size_t, box, f32, P(Features)])
    _bind(lib, 'sharp_jpeg_size', [ctypes.c_char_p, ctypes.c_size_t, P(i32), P(i32)])
    _bind(lib, 'sharp_jpeg_luma', [ctypes.c_char_p, ctypes.c_size_t, box, img])
    if hasattr(lib, 'sharp_jpeg_decode'):  # added within ABI 4
        _bind(lib, 'sharp_jpeg_decode', [ctypes.c_char_p, ctypes.c_size_t, P(ICBox), i32, img])
    _bind(lib, 'sharp_measure_cr3', [ctypes.c_char_p, box, f32, P(Features)])
    _bind(lib, 'sharp_cr3_jpeg', [ctypes.c_char_p, P(P(Blob))])
    _bind(lib, 'sharp_free_blob', [P(Blob)], None)
    _bind(lib, 'sharp_measure_cr3_batch', [i32, P(ctypes.c_char_p), box, P(f32), i32, P(Features), P(i32), P(i32)])
    _bind(lib, 'sharp_measure_debug', [img, box, f32, P(Features), P(Debug)])
    _bind(lib, 'sharp_free_debug', [P(Debug)], None)
    _bind(lib, 'sharp_subject_rgb', [img, box, P(Subject), vp])
    _bind(lib, 'sharp_subject_rgb_seeded', [img, box, vp, P(Subject), vp])
    _bind(lib, 'sharp_subject_rgb_hybrid', [img, box, vp, vp, P(Subject), vp, P(i32)])
    _bind(lib, 'sharp_measure_mask', [img, vp, f32, P(SubjectFeatures)])
    _bind(lib, 'sharp_mask_debug', [img, vp, f32, P(SubjectFeatures), P(Debug)])
    _bind(lib, 'sharp_mask_ex', [img, vp, vp, f32, i32, P(SubjectFeatures), P(SubjectFeaturesEx), vp, i32, P(Debug)])
    _bind(lib, 'sharp_raw_noise_a', [f64, P(RawNoise), P(f64)])
    _bind(lib, 'sharp_raw_ob_variance', [img, i32, d4])
    _bind(lib, 'sharp_raw_noise_frame', [img, i32, d4, f64, d4, P(i32), P(NoiseFrame)])
    _bind(lib, 'sharp_raw_lum_features', [img, i32, d4, d4, f64, P(RawNoise), i32, P(RawFeat)])
    _bind(lib, 'sharp_dn_params_default', [P(DnParams)])
    _bind(lib, 'sharp_raw_denoise_grey', [img, i32, d4, d4, d4, f64, P(RawNoise), P(DnParams), i32, img, P(DnInfo)])
    if hasattr(lib, 'sharp_raw_split_green_steepness'):
        _bind(
            lib,
            'sharp_raw_split_green_steepness',
            [
                P(ctypes.c_uint16),
                ctypes.c_ssize_t,
                P(ctypes.c_uint16),
                ctypes.c_ssize_t,
                i32,
                i32,
                f64,
                f64,
                f64,
                f64,
                P(ctypes.c_uint8),
                ctypes.c_ssize_t,
                P(RawSteep),
            ],
        )
    if hasattr(lib, 'sharp_raw_mosaic_split_green_steepness'):
        _bind(
            lib,
            'sharp_raw_mosaic_split_green_steepness',
            [img, i32, d4, f64, f64, P(ctypes.c_uint8), ctypes.c_ssize_t, P(RawSteep)],
        )
    if hasattr(lib, 'sharp_raw_mosaic_gated_cross'):
        _bind(
            lib,
            'sharp_raw_mosaic_gated_cross',
            [
                img,
                i32,
                d4,
                d4,
                f64,
                P(RawNoise),
                P(ICBox),
                P(ctypes.c_uint8),
                ctypes.c_ssize_t,
                P(RawGatedCross),
            ],
        )
    if hasattr(lib, 'sharp_eye_detect'):
        _bind(lib, 'sharp_eye_detect', [img, f32, f32, P(SharpEyeResult)])
    if hasattr(lib, 'sharp_head_step'):
        _bind(lib, 'sharp_head_step', [img, img, f32, f32, P(SharpHeadStepResult)])
    if hasattr(lib, 'sharp_patch_saliency'):
        _bind(lib, 'sharp_patch_saliency', [img, P(SharpPatchSaliencyResult)])
    if hasattr(lib, 'sharp_patch_step'):
        _bind(lib, 'sharp_patch_step', [img, img, f32, P(SharpPatchStepResult)])
    if hasattr(lib, 'sharp_fusion_score_single'):
        _bind(lib, 'sharp_fusion_score_single', [P(SharpFusionInput), P(SharpFusionUser), P(SharpFusionResult)])
    if hasattr(lib, 'sharp_fusion_score_burst'):
        _bind(
            lib, 'sharp_fusion_score_burst', [P(SharpFusionInput), i32, f64, P(SharpFusionUser), P(SharpFusionResult)]
        )
    if hasattr(lib, 'sharp_fusion_weight_at'):
        _bind(lib, 'sharp_fusion_weight_at', [i32, f64, f64, P(f64)])
    if hasattr(lib, 'sharp_fusion_burst_cache_create'):
        _bind(lib, 'sharp_fusion_burst_cache_create', [P(SharpFusionInput), i32, f64, P(P(SharpFusionBurstCache))])
    if hasattr(lib, 'sharp_fusion_score_burst_cached'):
        _bind(
            lib, 'sharp_fusion_score_burst_cached', [P(SharpFusionBurstCache), P(SharpFusionUser), P(SharpFusionResult)]
        )
    if hasattr(lib, 'sharp_fusion_burst_cache_free'):
        lib.sharp_fusion_burst_cache_free.argtypes = [P(SharpFusionBurstCache)]
        lib.sharp_fusion_burst_cache_free.restype = None
    _lib = lib
    return lib


def version():
    """the ABI version of the loaded library (sharp_abi_version)"""
    return load().sharp_abi_version()


def _check(rc, f=None):
    """f when rc is IC_OK, else SharpError with the library's message of the failed call"""
    if rc != 0:
        msg = load().sharp_last_error()
        e = SharpError(msg.decode() if msg else ERRORS.get(rc, 'error %d' % rc))
        e.rc = rc
        raise e
    return f


def get_isa():
    lib = load()
    v = ctypes.c_int32()
    _check(lib.sharp_get_isa(ctypes.byref(v)))
    return lib.sharp_isa_name(v.value).decode()


def available_isas():
    lib = load()
    out = []
    for n, i in ISAS.items():
        v = ctypes.c_int32()
        if lib.sharp_isa_available(i, ctypes.byref(v)) == 0 and v.value:
            out.append(n)
    return out


def set_isa(name):
    """force a path ('scalar', 'avx2', 'avx512', 'neon') or None for auto; returns the path in use"""
    lib = load()
    v = ctypes.c_int32()
    if lib.sharp_set_isa(-1 if name is None else ISAS[name], ctypes.byref(v)) != 0:
        raise SharpError('ISA %s not available on this CPU' % name)
    return get_isa()


def get_model():
    m = Model()
    _check(load().sharp_model_get(ctypes.byref(m)))
    return m


def default_model():
    m = Model()
    _check(load().sharp_model_default(ctypes.byref(m)))
    return m


def legacy_model():
    """the version-1 model: es_q75, hf_snr and an ISO term (kind 0)"""
    m = Model()
    _check(load().sharp_model_legacy(ctypes.byref(m)))
    return m


def set_model(m):
    _check(load().sharp_model_set(ctypes.byref(m)))


def classify(f, iso=0.0):
    """re-apply the current model to a Features (fills p_sharp and level)"""
    _check(load().sharp_classify(ctypes.byref(f), float(iso)))
    return f


def _box(b):
    """ic_box of a (x0, y0, x1, y1) sequence (rounded to ints; half-open)"""
    return ICBox(*(int(round(v)) for v in b))


def _array_image(a, dtypes, layout, what):
    """(ICImage, array) over a 2-D numpy array of one of dtypes (or 3-D H x W x 3 uint8 for IC_RGB8), unit column
    stride, any row stride; the array must stay alive while the image is used"""
    import numpy as np

    a = np.asarray(a)
    rgb = layout == IC_RGB8
    if a.dtype not in [np.dtype(t) for t in dtypes] or a.ndim != (3 if rgb else 2) or (rgb and a.shape[2] != 3):
        raise SharpError('%s needs a %s %s array' % (what, 'H x W x 3' if rgb else '2-D', '/'.join(dtypes)))
    if a.strides[-1] != a.itemsize or (rgb and a.strides[1] != 3):
        a = np.ascontiguousarray(a)
    if a.strides[0] % a.itemsize:
        a = np.ascontiguousarray(a)
    pixel = {np.dtype(np.uint8): IC_U8, np.dtype(np.uint16): IC_U16, np.dtype(np.float32): IC_F32}[a.dtype]
    return ICImage(a.ctypes.data, a.shape[1], a.shape[0], a.strides[0] // a.itemsize, pixel, layout), a


def measure_u8(img, box, iso=0.0, width=None, height=None, stride=None):
    """img: a 2-D uint8 numpy array (C-contiguous rows, any row stride) or a bytes-like buffer
    with width, height (and stride) given (sharp_measure)"""
    f = Features()
    if hasattr(img, '__array_interface__'):
        im, keep = _array_image(img, ('uint8',), IC_GREY, 'measure_u8')
    else:
        keep = (ctypes.c_char * len(img)).from_buffer_copy(img)
        im = ICImage(ctypes.addressof(keep), width, height, stride or width, IC_U8, IC_GREY)
    return _check(load().sharp_measure(ctypes.byref(im), ctypes.byref(_box(box)), float(iso), ctypes.byref(f)), f)


def measure_f32(img, box, iso=0.0):
    """img: a 2-D float32 numpy array (grey levels on the 0-255 scale, unit column stride)"""
    im, keep = _array_image(img, ('float32',), IC_GREY, 'measure_f32')
    f = Features()
    return _check(load().sharp_measure(ctypes.byref(im), ctypes.byref(_box(box)), float(iso), ctypes.byref(f)), f)


def debug_version():
    """version of the debug API, 0 when the library has none"""
    return DEBUG_VERSION if hasattr(load(), 'sharp_measure_debug') else 0


def _debug_dict(d):
    """copy a filled sharp_debug into numpy arrays / plain values (the library buffers are freed afterwards)"""
    import numpy as np

    def arr(ptr, shape, dt):
        n = int(np.prod(shape))
        if n == 0 or not ptr:
            return np.zeros(shape, dt)
        return np.ctypeslib.as_array(ptr, shape=(n,)).astype(dt, copy=True).reshape(shape)

    out = {
        k: getattr(d, k)
        for k in (
            'version',
            'isa',
            'x0',
            'y0',
            'w',
            'h',
            'noise_ref',
            'noise_sigma',
            'block',
            'blocks_x',
            'blocks_y',
            'block_range_thr',
            'grain_w',
            'grain_h',
            'tile',
            'cell',
            'n_off',
            'ob_amin',
            'ob_rstep',
            'iso',
            'z',
            't_b0',
            't_es',
            't_es2',
            't_hf',
            't_hp',
            't_ob',
            't_iso',
            'ob_imputed',
            'es',
            'es2',
            'hf',
            'hp',
            'tex_fallback',
        )
    }
    n = d.n_off
    out['isa_name'] = [k for k, v in ISAS.items() if v == d.isa][0] if d.isa in ISAS.values() else '?'
    out['box'] = tuple(d.box)
    out['grain_energy'] = list(d.grain_energy)
    out['grain_measured'], out['grain_limit'] = list(d.grain_measured), list(d.grain_limit)
    out['tex_energy'], out['tex_grain'] = list(d.tex_energy), list(d.tex_grain)
    out['offsets'] = list(d.offsets[:n])
    out['es_c50_off'], out['es_n50_off'] = list(d.es_c50_off[:n]), list(d.es_n50_off[:n])
    out['tiles_c_off'], out['tiles_n_off'] = list(d.tiles_c_off[:n]), list(d.tiles_n_off[:n])
    g = d.n_grid
    out['n_grid'] = g
    for k in ('grid_x', 'grid_y', 'grid_es_c50', 'grid_es_n50', 'grid_tiles_c', 'grid_tiles_n'):
        out[k] = list(getattr(d, k)[:g])
    out['model'] = d.model.as_dict()
    out['features'] = d.features.as_dict()
    out['crop'] = arr(d.crop, (d.h, d.w), np.float32)
    bs = (d.blocks_y, d.blocks_x)
    out['block_sigma'] = arr(d.block_sigma, bs, np.float32)
    out['block_range'] = arr(d.block_range, bs, np.float32)
    out['block_grey'] = arr(d.block_grey, bs, np.float32)
    out['block_used'] = arr(d.block_used, bs, np.uint8)
    out['grain_sigma'] = arr(d.grain_sigma, (d.grain_h, d.grain_w), np.float32)
    out['edge_c'] = arr(d.edge_c, (d.h, d.w), np.uint8)
    out['edge_n'] = arr(d.edge_n, (d.h, d.w), np.uint8)
    out['tiles'] = [{n: getattr(d.tiles[i], n) for n, _ in DebugTile._fields_} for i in range(d.n_tiles)]
    pts = np.zeros((d.n_points, 7), np.float32)
    if d.n_points:
        raw = np.ctypeslib.as_array(ctypes.cast(d.points, ctypes.POINTER(ctypes.c_float)), shape=(d.n_points * 7,))
        pts[:] = raw.reshape(d.n_points, 7)
        pts[:, 6] = np.ctypeslib.as_array(
            ctypes.cast(d.points, ctypes.POINTER(ctypes.c_int32)), shape=(d.n_points * 7,)
        ).reshape(d.n_points, 7)[:, 6]
    out['points'] = pts  # columns: x, y, sigma, weight, ratio, amp, pass
    return out


def _measure_debug(im, box, iso):
    lib = load()
    if not hasattr(lib, 'sharp_measure_debug'):
        raise SharpError('this libsharp has no debug API (sharp_measure_debug missing)')
    f, d = Features(), Debug()
    rc = lib.sharp_measure_debug(
        ctypes.byref(im), ctypes.byref(_box(box)), float(iso), ctypes.byref(f), ctypes.byref(d)
    )
    try:
        _check(rc, f)
        if d.version != DEBUG_VERSION:
            raise SharpError('sharp_debug version %d, this binding needs %d' % (d.version, DEBUG_VERSION))
        return f, _debug_dict(d)
    finally:
        lib.sharp_free_debug(ctypes.byref(d))


def measure_debug_u8(img, box, iso=0.0):
    """the measurement of measure_u8 (features bit-identical except ms) plus what it looked at:
    -> (Features, dict of numpy arrays and values; see sharp_debug in include/sharp/debug.h). img: 2-D uint8 array."""
    im, keep = _array_image(img, ('uint8',), IC_GREY, 'measure_debug_u8')
    return _measure_debug(im, box, iso)


def _mask_ptr(mask, width, height, what):
    """a C-contiguous width x height uint8 view of mask (bool or uint8; > 0 = subject) and the object holding it"""
    import numpy as np

    m = np.asarray(mask)
    if m.shape != (height, width):
        raise SharpError('%s: mask shape %r, image %r' % (what, m.shape, (height, width)))
    m = np.ascontiguousarray(m, dtype=np.uint8) if m.dtype != np.uint8 else np.ascontiguousarray(m)
    return m.__array_interface__['data'][0], m


def measure_mask_u8(img, mask, iso=0.0):
    """mask-aware features of the subject (sharp_measure_mask): img a 2-D uint8 array, mask the same shape
    (> 0 = subject) -> SubjectFeatures. Raises SharpError when the mask is empty or under 32 px a side."""
    lib = load()
    if not hasattr(lib, 'sharp_measure_mask'):
        raise SharpError('this libsharp has no mask features (sharp_measure_mask missing)')
    im, keep = _array_image(img, ('uint8',), IC_GREY, 'measure_mask_u8')
    mp, keepm = _mask_ptr(mask, im.width, im.height, 'measure_mask_u8')
    f = SubjectFeatures()
    return _check(lib.sharp_measure_mask(ctypes.byref(im), mp, float(iso), ctypes.byref(f)), f)


def measure_mask_debug_u8(img, mask, iso=0.0):
    """measure_mask_u8 with the debug kernel -> (SubjectFeatures, debug dict as measure_debug_u8: the mask
    call's region, only the tiles that met the band coverage)"""
    lib = load()
    if not hasattr(lib, 'sharp_mask_debug'):
        raise SharpError('this libsharp has no mask features (sharp_mask_debug missing)')
    im, keep = _array_image(img, ('uint8',), IC_GREY, 'measure_mask_debug_u8')
    mp, keepm = _mask_ptr(mask, im.width, im.height, 'measure_mask_debug_u8')
    f, d = SubjectFeatures(), Debug()
    rc = lib.sharp_mask_debug(ctypes.byref(im), mp, float(iso), ctypes.byref(f), ctypes.byref(d))
    try:
        _check(rc, f)
        return f, _debug_dict(d)
    finally:
        lib.sharp_free_debug(ctypes.byref(d))


def measure_mask_ex_u8(img, mask, iso=0.0, exclude=None, flags=MASK_REJECT, tiles_cap=4096):
    """sharp_mask_ex: measure_mask_u8 with occluder rejection (flags MASK_REJECT, MASK_KEEP_ALL) and an
    optional exclusion mask (same shape, > 0 = known not to be the subject) -> (SubjectFeatures, SubjectFeaturesEx,
    list of tile dicts: grid, box (crop px), es_c, es_n, cover, occ_frac, rejected)"""
    lib = load()
    if not hasattr(lib, 'sharp_mask_ex'):
        raise SharpError('this libsharp has no occluder rejection (sharp_mask_ex missing)')
    im, keep = _array_image(img, ('uint8',), IC_GREY, 'measure_mask_ex_u8')
    mp, keepm = _mask_ptr(mask, im.width, im.height, 'measure_mask_ex_u8')
    xp, keepx = _mask_ptr(exclude, im.width, im.height, 'measure_mask_ex_u8') if exclude is not None else (None, None)
    f, fx = SubjectFeatures(), SubjectFeaturesEx()
    tl = (MaskTile * tiles_cap)()
    rc = lib.sharp_mask_ex(
        ctypes.byref(im),
        mp,
        xp,
        float(iso),
        int(flags),
        ctypes.byref(f),
        ctypes.byref(fx),
        ctypes.cast(tl, ctypes.c_void_p),
        tiles_cap,
        None,
    )
    _check(rc, f)
    tiles = [
        dict(
            grid=t.grid,
            box=tuple(t.box),
            es_c=t.es_c,
            es_n=t.es_n,
            cover=t.cover,
            occ_frac=t.occ_frac,
            rejected=bool(t.rejected),
        )
        for t in tl[: min(fx.n_tiles, tiles_cap)]
    ]
    return f, fx, tiles


def subject_rgb(rgb, box, seed=None):
    """the subject finder (sharp_subject_rgb, or sharp_subject_rgb_seeded with a seed mask): rgb an H x W x 3
    uint8 array, box (x0, y0, x1, y1) in its pixels, seed None or an H x W mask (> 0 = likely subject)
    -> (Subject, H x W uint8 mask: 255 subject, 0 elsewhere)"""
    import numpy as np

    lib = load()
    im, a = _array_image(rgb, ('uint8',), IC_RGB8, 'subject_rgb')
    height, width = im.height, im.width
    out = Subject()
    m = np.zeros((height, width), np.uint8)
    mp = m.__array_interface__['data'][0]
    if seed is None:
        rc = lib.sharp_subject_rgb(ctypes.byref(im), ctypes.byref(_box(box)), ctypes.byref(out), mp)
    else:
        if not hasattr(lib, 'sharp_subject_rgb_seeded'):
            raise SharpError('this libsharp has no seeded subject finder (sharp_subject_rgb_seeded missing)')
        sp, keep = _mask_ptr(seed, width, height, 'subject_rgb')
        rc = lib.sharp_subject_rgb_seeded(ctypes.byref(im), ctypes.byref(_box(box)), sp, ctypes.byref(out), mp)
    _check(rc, out)
    return out, m


def subject_rgb_hybrid(rgb, box, seed, cam=None):
    """sharp_subject_rgb_hybrid: the seeded finder with the AF-box finder's mask `cam` (None, or an H x W mask,
    > 0 = subject) as a check against thin occluders -> (Subject, H x W uint8 mask, how: 1 when cam was used)"""
    import numpy as np

    lib = load()
    if not hasattr(lib, 'sharp_subject_rgb_hybrid'):
        raise SharpError('this libsharp has no hybrid subject finder (sharp_subject_rgb_hybrid missing)')
    im, a = _array_image(rgb, ('uint8',), IC_RGB8, 'subject_rgb_hybrid')
    height, width = im.height, im.width
    sp, keep = _mask_ptr(seed, width, height, 'subject_rgb_hybrid')
    cp, keep2 = (None, None) if cam is None else _mask_ptr(cam, width, height, 'subject_rgb_hybrid')
    out = Subject()
    how = ctypes.c_int32(0)
    m = np.zeros((height, width), np.uint8)
    rc = lib.sharp_subject_rgb_hybrid(
        ctypes.byref(im),
        ctypes.byref(_box(box)),
        sp,
        cp,
        ctypes.byref(out),
        m.__array_interface__['data'][0],
        ctypes.byref(how),
    )
    _check(rc, out)
    return out, m, how.value


def measure_debug_f32(img, box, iso=0.0):
    """as measure_debug_u8 for a 2-D float32 array (grey levels on the 0-255 scale)"""
    im, keep = _array_image(img, ('float32',), IC_GREY, 'measure_debug_f32')
    return _measure_debug(im, box, iso)


def measure_jpeg(jpg, box, iso=0.0):
    f = Features()
    return _check(load().sharp_measure_jpeg(jpg, len(jpg), ctypes.byref(_box(box)), float(iso), ctypes.byref(f)), f)


def jpeg_size(jpg):
    w, h = ctypes.c_int32(), ctypes.c_int32()
    _check(load().sharp_jpeg_size(jpg, len(jpg), ctypes.byref(w), ctypes.byref(h)))
    return w.value, h.value


def jpeg_luma(jpg, region):
    """uint8 grey plane of region (x0, y0, x1, y1) of the JPEG bytes jpg, the pixels of turbojpeg's TJPF_GRAY"""
    import numpy as np

    x0, y0, x1, y1 = (int(v) for v in region)
    out = np.empty((max(0, y1 - y0), max(0, x1 - x0)), np.uint8)
    oi = ICImage(out.ctypes.data, out.shape[1], out.shape[0], out.shape[1], IC_U8, IC_GREY)
    _check(load().sharp_jpeg_luma(jpg, len(jpg), ctypes.byref(ICBox(x0, y0, x1, y1)), ctypes.byref(oi)))
    return out


def jpeg_decode(jpg, region=None, scale=1, gray=False):
    """uint8 array of the JPEG bytes jpg, whole (region None) or cropped to region (x0, y0, x1, y1) in full-resolution
    pixels, at 1/scale size (scale 1, 2, 4 or 8): H x W x 3 RGB, or H x W grey (the luma plane) when gray. The decoded
    region is the cover of region in the scaled image, [x0 // scale, ceil(x1 / scale)); the pixels are
    libjpeg-turbo's cropped, scaled decode"""
    import numpy as np

    w, h = jpeg_size(jpg)
    if region is None:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0, y0, x1, y1 = (int(v) for v in region)
    ow, oh = -(-x1 // scale) - x0 // scale, -(-y1 // scale) - y0 // scale
    out = np.empty((max(1, oh), max(1, ow)) if gray else (max(1, oh), max(1, ow), 3), np.uint8)
    stride = out.strides[0]
    oi = ICImage(out.ctypes.data, out.shape[1], out.shape[0], stride, IC_U8, IC_GREY if gray else IC_RGB8)
    rb = None if region is None else ctypes.byref(ICBox(x0, y0, x1, y1))
    _check(load().sharp_jpeg_decode(jpg, len(jpg), rb, scale, ctypes.byref(oi)))
    return out


def measure_cr3(path, box, iso=0.0):
    f = Features()
    return _check(load().sharp_measure_cr3(os.fsencode(path), ctypes.byref(_box(box)), float(iso), ctypes.byref(f)), f)


def cr3_jpeg(path, read=True):
    """(offset, size, bytes or None) of the full-size JPEG embedded in a CR3"""
    lib = load()
    blob = ctypes.POINTER(Blob)()
    _check(lib.sharp_cr3_jpeg(os.fsencode(path), ctypes.byref(blob)))
    try:
        b = blob.contents
        data = ctypes.string_at(b.data, b.size) if read else None
        return b.offset, b.size, data
    finally:
        lib.sharp_free_blob(blob)


def measure_cr3_batch(paths, boxes, isos=None, threads=0):
    """measure many CR3 files with the library's own thread pool (threads <= 0: all cores); -> list of
    (ic_status, Features)"""
    lib = load()
    n = len(paths)
    cp = (ctypes.c_char_p * n)(*[os.fsencode(p) for p in paths])
    cb = (ICBox * n)(*[_box(b) for b in boxes])
    ci = None if isos is None else (ctypes.c_float * n)(*[float(v) for v in isos])
    out = (Features * n)()
    rc = (ctypes.c_int32 * n)()
    _check(lib.sharp_measure_cr3_batch(n, cp, cb, ci, int(threads), out, rc, None))
    return [(rc[i], out[i]) for i in range(n)]


def _raw_lib():
    lib = load()
    if not hasattr(lib, 'sharp_raw_lum_features'):
        raise SharpError('this libsharp has no RAW feature API')
    return lib


def _cfa(cfa):
    c = CFAS.get(cfa, cfa) if isinstance(cfa, str) else cfa
    if c not in (0, 1, 2, 3):
        raise ValueError('cfa must be one of %s or 0..3' % ', '.join(CFAS))
    return c


def _u16_image(img, what):
    """(ICImage of the Bayer mosaic, keep-alive array) of a 2-D uint16 numpy array"""
    import numpy as np

    a = np.asarray(img)
    if a.ndim != 2 or a.dtype != np.uint16:
        raise ValueError('%s must be a 2-D uint16 array' % what)
    return _array_image(a, ('uint16',), IC_CFA_RGGB, what)


def _noise(table):
    if table is None:
        return None, None
    iso, a = [float(v) for v in table[0]], [float(v) for v in table[1]]
    ci, ca = (ctypes.c_double * len(iso))(*iso), (ctypes.c_double * len(a))(*a)
    return RawNoise(min(len(iso), len(a)), ci, ca), (ci, ca)


def raw_noise_a(iso, table):
    """a(ISO) of the noise model; table = (iso list, a list), the caller's (the library has none of its own)"""
    t, _keep = _noise(table)
    out = ctypes.c_double()
    _check(_raw_lib().sharp_raw_noise_a(float(iso), None if t is None else ctypes.byref(t), ctypes.byref(out)))
    return out.value


def raw_noise_frame(band, cfa, black, white, ob_var, exclude=None):
    """Frame Noise (sharp_raw_noise_frame): the noise slope a of one frame from a band of its mosaic (2-D uint16 array;
    cfa of its top-left pixel; black and ob_var per plane R, G1, G2, B; exclude = (x0, y0, x1, y1) in plane px or None)
    -> NoiseFrame (status 0 = ok, a NaN otherwise)"""
    lib = _raw_lib()
    if not hasattr(lib, 'sharp_raw_noise_frame'):
        raise SharpError('this libsharp has no Frame Noise (sharp_raw_noise_frame)')
    im, _keep = _u16_image(band, 'band')
    if isinstance(black, (int, float)):
        black = (black,) * 4
    ex = None if exclude is None else (ctypes.c_int32 * 4)(*[int(v) for v in exclude])
    out = NoiseFrame()
    rc = lib.sharp_raw_noise_frame(
        ctypes.byref(im),
        _cfa(cfa),
        (ctypes.c_double * 4)(*[float(v) for v in black]),
        float(white),
        (ctypes.c_double * 4)(*[float(v) for v in ob_var]),
        ex,
        ctypes.byref(out),
    )
    if rc != -3:
        _check(rc)
    return rc, out


def raw_ob_variance(ob, cfa):
    """read-noise variance of the R, G1, G2, B planes of an optical-black strip (2-D uint16 array)"""
    lib = _raw_lib()
    im, _keep = _u16_image(ob, 'ob')
    v = (ctypes.c_double * 4)()
    _check(lib.sharp_raw_ob_variance(ctypes.byref(im), _cfa(cfa), v))
    return list(v)


def raw_lum_features(win, cfa, black, ob_var, iso, table=None, threads=1):
    """lum_r2post, lum_z2_log10 and diagnostics of a Bayer window (2-D uint16 array; cfa of its top-left
    pixel, 'RGGB'.. or 0..3; black and ob_var per plane R, G1, G2, B). -> (rc, RawFeat); rc -3 (IC_E_SMALL: window
    under 8 x 8) gives NaN features, other errors raise SharpError"""
    lib = _raw_lib()
    im, _keep = _u16_image(win, 'win')
    if isinstance(black, (int, float)):
        black = (black,) * 4
    t, _keep2 = _noise(table)
    out = RawFeat()
    rc = lib.sharp_raw_lum_features(
        ctypes.byref(im),
        _cfa(cfa),
        (ctypes.c_double * 4)(*[float(v) for v in black]),
        (ctypes.c_double * 4)(*[float(v) for v in ob_var]),
        float(iso),
        None if t is None else ctypes.byref(t),
        int(threads),
        ctypes.byref(out),
    )
    if rc != -3:
        _check(rc)
    return rc, out


def raw_denoise_grey(win, cfa, black, gain, ob_var, iso, table=None, threads=1, **params):
    """RAW denoiser (sharp_raw_denoise_grey): Bayer window (2-D uint16 array, at least 64 x 64; cfa of its top-left pixel)
    -> (float32 grey mosaic above black times gain, DnInfo). black, gain and ob_var per plane R, G1, G2, B.
    params: fields of sharp_dn_params (est and gain may be given by name, see DN_EST, DN_GAIN; the filter's
    gain form is `form=`, since `gain` is the white-balance gain)."""
    import numpy as np

    lib = load()
    if not hasattr(lib, 'sharp_raw_denoise_grey'):
        raise SharpError('this libsharp has no RAW denoiser')
    im, _keep = _u16_image(win, 'win')
    w, h = im.width, im.height
    if isinstance(black, (int, float)):
        black = (black,) * 4
    par = DnParams()
    _check(lib.sharp_dn_params_default(ctypes.byref(par)))
    for k, v in params.items():
        if k == 'form':
            k = 'gain'
            v = DN_GAIN.get(v, v)
        elif k == 'est':
            v = DN_EST.get(v, v)
        if not hasattr(par, k) or k.startswith('reserved'):
            raise ValueError('unknown denoiser parameter %r' % k)
        setattr(par, k, type(getattr(par, k))(v))
    t, _keep2 = _noise(table)
    out = np.empty((h, w), np.float32)
    oi = ICImage(out.ctypes.data, w, h, w, IC_F32, IC_GREY)
    info = DnInfo()
    d4 = ctypes.c_double * 4
    rc = lib.sharp_raw_denoise_grey(
        ctypes.byref(im),
        _cfa(cfa),
        d4(*[float(v) for v in black]),
        d4(*[float(v) for v in gain]),
        d4(*[float(v) for v in ob_var]),
        float(iso),
        None if t is None else ctypes.byref(t),
        ctypes.byref(par),
        int(threads),
        ctypes.byref(oi),
        ctypes.byref(info),
    )
    _check(rc)
    return out, info


def raw_split_green_steepness(win, cfa='RGGB', black=0.0, sf=0.7, sc=2.0, mask=None):
    """Split-Green Steepness (sharp_raw_mosaic_split_green_steepness): Bayer window (2-D uint16 array)
    -> RawSteep.
    Evaluates noise-unbiased steepness using cross-gradient products between Fourier-shifted G2 and G1.
    """
    import numpy as np

    lib = load()
    if not hasattr(lib, 'sharp_raw_mosaic_split_green_steepness'):
        raise SharpError('this libsharp has no raw split green steepness')
    im, _keep = _u16_image(win, 'win')
    if isinstance(black, (int, float)):
        black = (black,) * 4
    out = RawSteep()
    d4 = ctypes.c_double * 4
    m_ptr = None
    m_stride = 0
    _m_keep = None
    if mask is not None:
        m_arr = np.ascontiguousarray(mask, dtype=np.uint8)
        _m_keep = m_arr
        m_ptr = m_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        m_stride = m_arr.shape[1] if m_arr.ndim > 1 else m_arr.shape[0]
    rc = lib.sharp_raw_mosaic_split_green_steepness(
        ctypes.byref(im),
        _cfa(cfa),
        d4(*[float(v) for v in black]),
        float(sf),
        float(sc),
        m_ptr,
        m_stride,
        ctypes.byref(out),
    )
    _check(rc)
    return out


def raw_split_green_planes_steepness(g1, g2, dr=-0.5, dc=0.5, sf=0.7, sc=2.0, mask=None):
    """Split-Green Steepness on raw G1 and G2 half-res planes (2-D uint16 arrays) -> RawSteep."""
    import numpy as np

    lib = load()
    if not hasattr(lib, 'sharp_raw_split_green_steepness'):
        raise SharpError('this libsharp has no raw split green steepness')
    a1 = np.ascontiguousarray(g1, dtype=np.uint16)
    a2 = np.ascontiguousarray(g2, dtype=np.uint16)
    if a1.ndim != 2 or a2.ndim != 2 or a1.shape != a2.shape:
        raise ValueError('g1 and g2 must be 2-D uint16 arrays of identical shape')
    h2, w2 = a1.shape
    out = RawSteep()
    m_ptr = None
    m_stride = 0
    _m_keep = None
    if mask is not None:
        m_arr = np.ascontiguousarray(mask, dtype=np.uint8)
        _m_keep = m_arr
        m_ptr = m_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        m_stride = m_arr.shape[1] if m_arr.ndim > 1 else m_arr.shape[0]
    rc = lib.sharp_raw_split_green_steepness(
        a1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        w2,
        a2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        w2,
        h2,
        w2,
        float(dr),
        float(dc),
        float(sf),
        float(sc),
        m_ptr,
        m_stride,
        ctypes.byref(out),
    )
    _check(rc)
    return out


def raw_mosaic_gated_cross(win, cfa='RGGB', black=0.0, ob_var=0.0, iso=100.0, table=None, zone=None, mask=None):
    """RAW Edge Gated Cross (sharp_raw_mosaic_gated_cross): Bayer window (2-D uint16 array; cfa of its top-left
    pixel, 'RGGB'.. or 0..3; black and ob_var per plane R, G1, G2, B; iso; noise table; optional zone box and mask).
    -> (rc, RawGatedCross); rc -3 (IC_E_SMALL: window under 8 x 8) gives NaN features, other errors raise SharpError
    """
    import numpy as np

    lib = load()
    if not hasattr(lib, 'sharp_raw_mosaic_gated_cross'):
        raise SharpError('this libsharp has no raw mosaic gated cross (sharp_raw_mosaic_gated_cross)')
    im, _keep = _u16_image(win, 'win')
    if isinstance(black, (int, float)):
        black = (black,) * 4
    if isinstance(ob_var, (int, float)):
        ob_var = (ob_var,) * 4
    if table is None:
        table = ([float(iso)], [1.0])
    elif isinstance(table, (int, float)):
        table = ([float(iso)], [float(table)])
    t, _keep2 = _noise(table)
    out = RawGatedCross()
    z_box = None
    if zone is not None:
        z_box = _box(zone)
    m_ptr = None
    m_stride = 0
    _m_keep = None
    if mask is not None:
        m_arr = np.ascontiguousarray(mask, dtype=np.uint8)
        H, W = win.shape[:2]
        if m_arr.shape == (H // 2, W // 2):
            m_arr = np.repeat(np.repeat(m_arr, 2, axis=0), 2, axis=1)
        elif m_arr.shape != (H, W):
            raise ValueError(f'mask shape {m_arr.shape} must be ({H}, {W}) or ({H // 2}, {W // 2})')
        _m_keep = m_arr
        m_ptr = m_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        m_stride = m_arr.shape[1] if m_arr.ndim > 1 else m_arr.shape[0]
    rc = lib.sharp_raw_mosaic_gated_cross(
        ctypes.byref(im),
        _cfa(cfa),
        (ctypes.c_double * 4)(*[float(v) for v in black]),
        (ctypes.c_double * 4)(*[float(v) for v in ob_var]),
        float(iso),
        None if t is None else ctypes.byref(t),
        None if z_box is None else ctypes.byref(z_box),
        m_ptr,
        m_stride,
        ctypes.byref(out),
    )
    if rc != -3:
        _check(rc)


def eye_detect(gray_u8, r_min=6.0, r_max=24.0):
    """Detect bird eye within a grayscale image crop using FRST (sharp_eye_detect).
    gray_u8: 2-D uint8 array.
    -> SharpEyeResult
    """
    lib = load()
    if not hasattr(lib, 'sharp_eye_detect'):
        raise SharpError('this libsharp has no sharp_eye_detect')
    im, _keep = _array_image(gray_u8, ('uint8',), IC_GREY, 'eye_detect')
    res = SharpEyeResult()
    rc = lib.sharp_eye_detect(ctypes.byref(im), float(r_min), float(r_max), ctypes.byref(res))
    _check(rc)
    return res


def head_step(ref_head_u8, cur_crop_u8, ref_eye_x, ref_eye_y):
    """Track rigid head patch and refine eye landmark (sharp_head_step).
    ref_head_u8, cur_crop_u8: 2-D uint8 arrays.
    -> SharpHeadStepResult
    """
    lib = load()
    if not hasattr(lib, 'sharp_head_step'):
        raise SharpError('this libsharp has no sharp_head_step')
    im_ref, _k1 = _array_image(ref_head_u8, ('uint8',), IC_GREY, 'head_step ref')
    im_cur, _k2 = _array_image(cur_crop_u8, ('uint8',), IC_GREY, 'head_step cur')
    res = SharpHeadStepResult()
    rc = lib.sharp_head_step(
        ctypes.byref(im_ref),
        ctypes.byref(im_cur),
        float(ref_eye_x),
        float(ref_eye_y),
        ctypes.byref(res),
    )
    _check(rc)
    return res


def patch_saliency(patch_u8):
    """Evaluate texture saliency of a patch crop using structure tensor and RMS contrast (sharp_patch_saliency).
    patch_u8: 2-D uint8 array.
    -> SharpPatchSaliencyResult
    """
    lib = load()
    if not hasattr(lib, 'sharp_patch_saliency'):
        raise SharpError('this libsharp has no sharp_patch_saliency')
    im, _keep = _array_image(patch_u8, ('uint8',), IC_GREY, 'patch_saliency')
    res = SharpPatchSaliencyResult()
    rc = lib.sharp_patch_saliency(ctypes.byref(im), ctypes.byref(res))
    _check(rc)
    return res


def patch_step(ref_patch_u8, cur_crop_u8, search_radius=16.0):
    """Track landmark patch with forward-backward drift gating (sharp_patch_step).
    ref_patch_u8, cur_crop_u8: 2-D uint8 arrays.
    search_radius: maximum search radius in pixels.
    -> SharpPatchStepResult
    """
    lib = load()
    if not hasattr(lib, 'sharp_patch_step'):
        raise SharpError('this libsharp has no sharp_patch_step')
    im_ref, _k1 = _array_image(ref_patch_u8, ('uint8',), IC_GREY, 'patch_step ref')
    im_cur, _k2 = _array_image(cur_crop_u8, ('uint8',), IC_GREY, 'patch_step cur')
    res = SharpPatchStepResult()
    rc = lib.sharp_patch_step(
        ctypes.byref(im_ref),
        ctypes.byref(im_cur),
        float(search_radius),
        ctypes.byref(res),
    )
    _check(rc)
    return res


def _make_fusion_input(d):
    if isinstance(d, SharpFusionInput):
        return d
    nan = float('nan')
    inp = SharpFusionInput()
    inp.sn_ref = float(d.get('sn_ref', 0.0) if d.get('sn_ref') is not None else 0.0)
    inp.fa_p = float(d.get('fa_p', nan) if d.get('fa_p') is not None else nan)
    inp.fa_tile75 = float(d.get('fa_tile75', nan) if d.get('fa_tile75') is not None else nan)
    inp.x_E = float(d.get('x_E', nan) if d.get('x_E') is not None else nan)
    inp.es_n50 = float(d.get('es_n50', nan) if d.get('es_n50') is not None else nan)
    inp.tdf = float(d.get('tdf', nan) if d.get('tdf') is not None else nan)
    inp.tdm = float(d.get('tdm', nan) if d.get('tdm') is not None else nan)
    inp.airy = float(d.get('airy', 0.0) if d.get('airy') is not None else 0.0)
    inp.box_src = 1 if (d.get('box_src') == 'jpeg' or d.get('box_src') == 1) else 0
    return inp


def _make_fusion_user(u):
    if u is None:
        return None
    if isinstance(u, SharpFusionUser):
        return u
    usr = SharpFusionUser()
    inputs = ('fa_p', 'fa_tile75', 'x_E', 'les', 'tdf', 'tdm')
    if isinstance(u, (tuple, list)):
        for i in range(min(4, len(u))):
            usr.b[i] = float(u[i])
        w = getattr(u, 'w', {}) or {}
        for i, name in enumerate(inputs):
            usr.w_inputs[i] = float(w.get(name, 0.0))
        usr.c_shift = float(getattr(u, 'c', 0.0) or 0.0)
        usr.n_scale = float(getattr(u, 'n', 0.0) or 0.0)
        usr.h_scale = float(getattr(u, 'h', 0.0) or 0.0)
    elif isinstance(u, dict):
        b = u.get('b', (0.0, 0.0, 0.0, 0.0))
        for i in range(min(4, len(b))):
            usr.b[i] = float(b[i])
        w = u.get('w', {}) or {}
        for i, name in enumerate(inputs):
            usr.w_inputs[i] = float(w.get(name, 0.0))
        usr.c_shift = float(u.get('c_shift', u.get('c', 0.0)))
        usr.n_scale = float(u.get('n_scale', u.get('n', 0.0)))
        usr.h_scale = float(u.get('h_scale', u.get('h', 0.0)))
    return usr


def fusion_score_single(input_dict_or_struct, user=None):
    """Compute Fusion Score for a single frame (sharp_fusion_score_single).
    input_dict_or_struct: dict with sn_ref, fa_p, fa_tile75, x_E, es_n50, tdf, tdm, airy, box_src
    user: optional user weights (WSet, tuple of 4 balances, or SharpFusionUser)
    -> SharpFusionResult
    """
    lib = load()
    if not hasattr(lib, 'sharp_fusion_score_single'):
        raise SharpError('this libsharp has no sharp_fusion_score_single')
    inp = _make_fusion_input(input_dict_or_struct)
    usr = _make_fusion_user(user)
    res = SharpFusionResult()
    rc = lib.sharp_fusion_score_single(
        ctypes.byref(inp),
        None if usr is None else ctypes.byref(usr),
        ctypes.byref(res),
    )
    _check(rc)
    return res


def fusion_score_burst(inputs, max_reg=None, user=None):
    """Compute Fusion Score for a burst of frames (sharp_fusion_score_burst).
    inputs: list of feature dicts or SharpFusionInput
    max_reg: optional max registration displacement (px)
    user: optional user weights (WSet, tuple of 4 balances, or SharpFusionUser)
    -> list of SharpFusionResult
    """
    lib = load()
    if not hasattr(lib, 'sharp_fusion_score_burst'):
        raise SharpError('this libsharp has no sharp_fusion_score_burst')
    n = len(inputs)
    if n == 0:
        return []
    in_arr = (SharpFusionInput * n)(*[_make_fusion_input(f) for f in inputs])
    out_arr = (SharpFusionResult * n)()
    usr = _make_fusion_user(user)
    mr = float(max_reg) if (max_reg is not None and not math.isnan(max_reg)) else float('nan')
    rc = lib.sharp_fusion_score_burst(
        in_arr,
        n,
        mr,
        None if usr is None else ctypes.byref(usr),
        out_arr,
    )
    _check(rc)
    return list(out_arr)


def fusion_weight_at(input_index_or_name, ln, max_reg=None):
    """Compute linear total weight of an input at noise level ln (sharp_fusion_weight_at).
    input_index_or_name: 0..5 or 'fa_p', 'fa_tile75', 'x_E', 'les', 'tdf', 'tdm'
    ln: noise level
    max_reg: optional max registration displacement
    -> float
    """
    lib = load()
    if not hasattr(lib, 'sharp_fusion_weight_at'):
        raise SharpError('this libsharp has no sharp_fusion_weight_at')
    names = ('fa_p', 'fa_tile75', 'x_E', 'les', 'tdf', 'tdm')
    if isinstance(input_index_or_name, str):
        if input_index_or_name not in names:
            raise ValueError(f'unknown input name: {input_index_or_name}')
        idx = names.index(input_index_or_name)
    else:
        idx = int(input_index_or_name)
    mr = float(max_reg) if (max_reg is not None and not math.isnan(max_reg)) else float('nan')
    out_w = ctypes.c_double()
    rc = lib.sharp_fusion_weight_at(idx, float(ln), mr, ctypes.byref(out_w))
    _check(rc)
    return out_w.value


class FusionBurstCache:
    """Precomputed burst cache for rapid Fusion Score re-evaluation when sliders change.

    Usage:
        with FusionBurstCache(inputs, max_reg) as cache:
            results1 = cache.score(user_overlay_1)
            results2 = cache.score(user_overlay_2)
    """

    def __init__(self, inputs, max_reg=None):
        lib = load()
        if not hasattr(lib, 'sharp_fusion_burst_cache_create'):
            raise SharpError('this libsharp has no sharp_fusion_burst_cache_create')
        self._lib = lib
        n = len(inputs)
        self.count = n
        if n == 0:
            self._handle = None
            return
        in_arr = (SharpFusionInput * n)(*[_make_fusion_input(f) for f in inputs])
        mr = float(max_reg) if (max_reg is not None and not math.isnan(max_reg)) else float('nan')
        handle = ctypes.POINTER(SharpFusionBurstCache)()
        rc = lib.sharp_fusion_burst_cache_create(in_arr, n, mr, ctypes.byref(handle))
        _check(rc)
        self._handle = handle

    def score(self, user=None):
        if self._handle is None or self.count == 0:
            return []
        usr = _make_fusion_user(user)
        out_arr = (SharpFusionResult * self.count)()
        rc = self._lib.sharp_fusion_score_burst_cached(
            self._handle,
            None if usr is None else ctypes.byref(usr),
            out_arr,
        )
        _check(rc)
        return list(out_arr)

    def close(self):
        if getattr(self, '_handle', None) is not None:
            self._lib.sharp_fusion_burst_cache_free(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


if __name__ == '__main__':
    import time

    if len(sys.argv) < 6:
        print('usage: sharplib.py FILE.CR3 x0 y0 x1 y1 [iso]')
        sys.exit(2)
    print('libsharp', version(), 'isa', get_isa(), 'available', available_isas())
    b = [int(v) for v in sys.argv[2:6]]
    iso = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
    t = time.perf_counter()
    f = measure_cr3(sys.argv[1], b, iso)
    print('%.1f ms total' % ((time.perf_counter() - t) * 1e3))
    for k, v in f.as_dict().items():
        print('  %-12s %s' % (k, v))
