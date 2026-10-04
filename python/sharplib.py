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

import ctypes, ctypes.util, os, sys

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
    ('band', ctypes.c_int),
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
DEBUG_VERSION = 3  # SHARP_DEBUG_VERSION the Debug structure below matches
BANDS = ('nodata', 'soft', 'unsure', 'likely', 'sharp', 'noedge', 'wrongpart')
ISAS = {'scalar': 0, 'avx2': 1, 'avx512': 2, 'neon': 3}
ERRORS = {
    0: 'ok',
    -1: 'bad argument',
    -2: 'out of memory',
    -3: 'box too small',
    -4: 'jpeg decode failed',
    -5: 'file read failed',
    -6: 'not a CR3 with an embedded JPEG',
    -7: 'HDR PQ CR3: the embedded images are HEVC, there is no full-size JPEG',
    -8: 'internal error (a C++ exception inside the library)',
}


class Features(ctypes.Structure):
    _fields_ = _FIELDS

    def as_dict(self):
        d = {}
        for name, _ in _FIELDS:
            v = getattr(self, name)
            d[name] = tuple(v) if name == 'box' else v
        d['band_name'] = BANDS[self.band] if 0 <= self.band < len(BANDS) else '?'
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
RAWFEAT_VERSION = 1  # SHARP_RAWFEAT_VERSION the RawFeat structure below matches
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


class SharpError(RuntimeError):
    pass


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


def load():
    """the ctypes library handle (loaded on first use)"""
    global _lib
    if _lib is not None:
        return _lib
    err = None
    for p in _candidates():
        try:
            lib = ctypes.CDLL(p)
            if lib.sharp_version() != 3:
                raise OSError('%s is libsharp version %d, this binding needs 3' % (p, lib.sharp_version()))
            break
        except (OSError, AttributeError) as e:
            err = e
    else:
        raise SharpError('libsharp not found (set SHARP_LIB); last error: %s' % err)
    P = ctypes.POINTER
    lib.sharp_version.restype = ctypes.c_int
    lib.sharp_isa_name.restype = ctypes.c_char_p
    lib.sharp_isa_name.argtypes = [ctypes.c_int]
    lib.sharp_isa_available.argtypes = [ctypes.c_int]
    lib.sharp_get_isa.restype = ctypes.c_int
    lib.sharp_set_isa.argtypes = [ctypes.c_int]
    lib.sharp_model_default.argtypes = [P(Model)]
    lib.sharp_model_legacy.argtypes = [P(Model)]
    lib.sharp_model_get.argtypes = [P(Model)]
    lib.sharp_model_set.argtypes = [P(Model)]
    lib.sharp_classify.argtypes = [P(Features), ctypes.c_float]
    lib.sharp_band_name.restype = ctypes.c_char_p
    lib.sharp_measure_u8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_ssize_t,
        ctypes.c_int * 4,
        ctypes.c_float,
        P(Features),
    ]
    lib.sharp_measure_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_ssize_t,
        ctypes.c_int * 4,
        ctypes.c_float,
        P(Features),
    ]
    lib.sharp_measure_jpeg.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int * 4, ctypes.c_float, P(Features)]
    lib.sharp_jpeg_size.argtypes = [ctypes.c_char_p, ctypes.c_size_t, P(ctypes.c_int), P(ctypes.c_int)]
    lib.sharp_measure_cr3.argtypes = [ctypes.c_char_p, ctypes.c_int * 4, ctypes.c_float, P(Features)]
    lib.sharp_cr3_jpeg.argtypes = [ctypes.c_char_p, P(ctypes.c_uint64), P(ctypes.c_uint64), P(ctypes.c_void_p)]
    lib.sharp_free.argtypes = [ctypes.c_void_p]
    lib.sharp_measure_cr3_batch.argtypes = [
        ctypes.c_int,
        P(ctypes.c_char_p),
        P(ctypes.c_int),
        P(ctypes.c_float),
        ctypes.c_int,
        P(Features),
        P(ctypes.c_int),
    ]
    if hasattr(lib, 'sharp_jpeg_luma_u8'):  # grey crop decode (absent in older libraries)
        ci = ctypes.c_int
        lib.sharp_jpeg_luma_u8.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ci,
            ci,
            ci,
            ci,
            ctypes.c_void_p,
            ctypes.c_ssize_t,
        ]
    if hasattr(lib, 'sharp_debug_version'):  # debug API (absent in libraries built before it)
        lib.sharp_debug_version.restype = ctypes.c_int
        lib.sharp_measure_debug_u8.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ssize_t,
            ctypes.c_int * 4,
            ctypes.c_float,
            P(Features),
            P(Debug),
        ]
        lib.sharp_measure_debug_f32.argtypes = lib.sharp_measure_debug_u8.argtypes
        lib.sharp_debug_free.argtypes = [P(Debug)]
    if hasattr(lib, 'sharp_subject_rgb'):
        lib.sharp_subject_rgb.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ssize_t,
            ctypes.c_int * 4,
            P(Subject),
            ctypes.c_void_p,
        ]
    if hasattr(lib, 'sharp_subject_rgb_seeded'):  # Subject-mode calls (absent in libraries built before them)
        lib.sharp_subject_rgb_seeded.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ssize_t,
            ctypes.c_int * 4,
            ctypes.c_void_p,
            P(Subject),
            ctypes.c_void_p,
        ]
    if hasattr(lib, 'sharp_subject_rgb_hybrid'):
        lib.sharp_subject_rgb_hybrid.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ssize_t,
            ctypes.c_int * 4,
            ctypes.c_void_p,
            ctypes.c_void_p,
            P(Subject),
            ctypes.c_void_p,
            P(ctypes.c_int),
        ]
    if hasattr(lib, 'sharp_measure_mask_u8'):
        lib.sharp_measure_mask_u8.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ssize_t,
            ctypes.c_void_p,
            ctypes.c_float,
            P(SubjectFeatures),
        ]
        lib.sharp_measure_mask_debug_u8.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ssize_t,
            ctypes.c_void_p,
            ctypes.c_float,
            P(SubjectFeatures),
            P(Debug),
        ]
    if hasattr(lib, 'sharp_measure_mask_ex_u8'):
        lib.sharp_measure_mask_ex_u8.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ssize_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_int,
            P(SubjectFeatures),
            P(SubjectFeaturesEx),
            ctypes.c_void_p,
            ctypes.c_int,
            P(Debug),
        ]
    if hasattr(lib, 'sharp_rawfeat_version'):  # RAW features (absent in libraries built before them)
        u16, d4 = P(ctypes.c_uint16), ctypes.c_double * 4
        lib.sharp_rawfeat_version.restype = ctypes.c_int
        lib.sharp_raw_noise_table.argtypes = [ctypes.c_int, P(ctypes.c_double), P(ctypes.c_double)]
        lib.sharp_raw_noise_a.restype = ctypes.c_double
        lib.sharp_raw_noise_a.argtypes = [ctypes.c_double, P(RawNoise)]
        lib.sharp_raw_ob_variance.argtypes = [u16, ctypes.c_int, ctypes.c_int, ctypes.c_ssize_t, ctypes.c_int, d4]
        lib.sharp_raw_lum_features.argtypes = [
            u16,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ssize_t,
            ctypes.c_int,
            d4,
            d4,
            ctypes.c_double,
            P(RawNoise),
            ctypes.c_int,
            P(RawFeat),
        ]
    if hasattr(lib, 'sharp_denoise_version'):  # RAW denoiser (absent in older libraries)
        u16, d4 = P(ctypes.c_uint16), ctypes.c_double * 4
        lib.sharp_denoise_version.restype = ctypes.c_int
        lib.sharp_dn_params_default.restype = None
        lib.sharp_dn_params_default.argtypes = [P(DnParams)]
        lib.sharp_raw_denoise_grey.argtypes = [
            u16,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ssize_t,
            ctypes.c_int,
            d4,
            d4,
            d4,
            ctypes.c_double,
            P(RawNoise),
            P(DnParams),
            ctypes.c_int,
            P(ctypes.c_float),
            ctypes.c_ssize_t,
            P(DnInfo),
        ]
    _lib = lib
    return lib


def version():
    return load().sharp_version()


def get_isa():
    lib = load()
    return lib.sharp_isa_name(lib.sharp_get_isa()).decode()


def available_isas():
    lib = load()
    return [n for n, i in ISAS.items() if lib.sharp_isa_available(i)]


def set_isa(name):
    """force a path ('scalar', 'avx2', 'avx512', 'neon') or None for auto; returns the path in use"""
    lib = load()
    rc = lib.sharp_set_isa(-1 if name is None else ISAS[name])
    if rc < 0:
        raise SharpError('ISA %s not available on this CPU' % name)
    return get_isa()


def get_model():
    m = Model()
    load().sharp_model_get(ctypes.byref(m))
    return m


def default_model():
    m = Model()
    load().sharp_model_default(ctypes.byref(m))
    return m


def legacy_model():
    """the version-1 model: es_q75, hf_snr and an ISO term (kind 0)"""
    m = Model()
    load().sharp_model_legacy(ctypes.byref(m))
    return m


def set_model(m):
    load().sharp_model_set(ctypes.byref(m))


def classify(f, iso=0.0):
    """re-apply the current model to a Features (fills p_sharp and band)"""
    load().sharp_classify(ctypes.byref(f), float(iso))
    return f


def _box(b):
    return (ctypes.c_int * 4)(*(int(round(v)) for v in b))


def _check(rc, f):
    if rc != 0:
        raise SharpError(ERRORS.get(rc, 'error %d' % rc))
    return f


def measure_u8(img, box, iso=0.0, width=None, height=None, stride=None):
    """img: a 2-D uint8 numpy array (C-contiguous rows, any row stride) or a bytes-like buffer
    with width, height (and stride) given"""
    lib = load()
    f = Features()
    if hasattr(img, '__array_interface__'):
        ai = img.__array_interface__
        if ai['typestr'] not in ('|u1',) or len(ai['shape']) != 2:
            raise SharpError('measure_u8 needs a 2-D uint8 array')
        height, width = ai['shape']
        strides = ai.get('strides')
        stride = width if strides is None else strides[0]
        if strides is not None and strides[1] != 1:
            raise SharpError('measure_u8 needs unit column stride')
        ptr = ai['data'][0]
        rc = lib.sharp_measure_u8(ptr, width, height, stride, _box(box), float(iso), ctypes.byref(f))
        return _check(rc, f)
    buf = (ctypes.c_char * len(img)).from_buffer_copy(img)
    rc = lib.sharp_measure_u8(
        ctypes.addressof(buf), width, height, stride or width, _box(box), float(iso), ctypes.byref(f)
    )
    return _check(rc, f)


def measure_f32(img, box, iso=0.0):
    """img: a 2-D float32 numpy array (grey levels on the 0-255 scale, unit column stride)"""
    ai = img.__array_interface__
    if ai['typestr'] != '<f4' or len(ai['shape']) != 2:
        raise SharpError('measure_f32 needs a 2-D float32 array')
    height, width = ai['shape']
    strides = ai.get('strides')
    if strides is not None and strides[1] != 4:
        raise SharpError('measure_f32 needs unit column stride')
    stride = width if strides is None else strides[0] // 4
    f = Features()
    rc = load().sharp_measure_f32(ai['data'][0], width, height, stride, _box(box), float(iso), ctypes.byref(f))
    return _check(rc, f)


def debug_version():
    """version of the debug API, 0 when the library has none"""
    lib = load()
    return lib.sharp_debug_version() if hasattr(lib, 'sharp_debug_version') else 0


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


def _measure_debug(fn, ptr, width, height, stride, box, iso):
    lib = load()
    if not hasattr(lib, 'sharp_debug_version'):
        raise SharpError('this libsharp has no debug API (sharp_debug_version missing)')
    if lib.sharp_debug_version() != DEBUG_VERSION:
        raise SharpError(
            'libsharp debug API version %d, this binding needs %d' % (lib.sharp_debug_version(), DEBUG_VERSION)
        )
    f, d = Features(), Debug()
    rc = fn(ptr, width, height, stride, _box(box), float(iso), ctypes.byref(f), ctypes.byref(d))
    try:
        _check(rc, f)
        return f, _debug_dict(d)
    finally:
        lib.sharp_debug_free(ctypes.byref(d))


def measure_debug_u8(img, box, iso=0.0):
    """the measurement of measure_u8 (features bit-identical except ms) plus what it looked at:
    -> (Features, dict of numpy arrays and values; see sharp_debug in include/sharp.h). img: 2-D uint8 array."""
    ai = img.__array_interface__
    if ai['typestr'] != '|u1' or len(ai['shape']) != 2:
        raise SharpError('measure_debug_u8 needs a 2-D uint8 array')
    height, width = ai['shape']
    strides = ai.get('strides')
    if strides is not None and strides[1] != 1:
        raise SharpError('measure_debug_u8 needs unit column stride')
    stride = width if strides is None else strides[0]
    return _measure_debug(load().sharp_measure_debug_u8, ai['data'][0], width, height, stride, box, iso)


def _gray_ptr(img, what):
    ai = img.__array_interface__
    if ai['typestr'] != '|u1' or len(ai['shape']) != 2:
        raise SharpError('%s needs a 2-D uint8 array' % what)
    height, width = ai['shape']
    strides = ai.get('strides')
    if strides is not None and strides[1] != 1:
        raise SharpError('%s needs unit column stride' % what)
    return ai['data'][0], width, height, (width if strides is None else strides[0])


def _mask_ptr(mask, width, height, what):
    """a C-contiguous width x height uint8 view of mask (bool or uint8; > 0 = subject) and the object holding it"""
    import numpy as np

    m = np.asarray(mask)
    if m.shape != (height, width):
        raise SharpError('%s: mask shape %r, image %r' % (what, m.shape, (height, width)))
    m = np.ascontiguousarray(m, dtype=np.uint8) if m.dtype != np.uint8 else np.ascontiguousarray(m)
    return m.__array_interface__['data'][0], m


def measure_mask_u8(img, mask, iso=0.0):
    """mask-aware features of the subject (sharp_measure_mask_u8): img a 2-D uint8 array, mask the same shape
    (> 0 = subject) -> SubjectFeatures. Raises SharpError when the mask is empty or under 32 px a side."""
    lib = load()
    if not hasattr(lib, 'sharp_measure_mask_u8'):
        raise SharpError('this libsharp has no mask features (sharp_measure_mask_u8 missing)')
    ptr, width, height, stride = _gray_ptr(img, 'measure_mask_u8')
    mp, keep = _mask_ptr(mask, width, height, 'measure_mask_u8')
    f = SubjectFeatures()
    rc = lib.sharp_measure_mask_u8(ptr, width, height, stride, mp, float(iso), ctypes.byref(f))
    return _check(rc, f)


def measure_mask_debug_u8(img, mask, iso=0.0):
    """measure_mask_u8 with the debug kernel -> (SubjectFeatures, debug dict as measure_debug_u8: the mask
    call's region, only the tiles that met the band coverage)"""
    lib = load()
    if not hasattr(lib, 'sharp_measure_mask_debug_u8'):
        raise SharpError('this libsharp has no mask features (sharp_measure_mask_debug_u8 missing)')
    ptr, width, height, stride = _gray_ptr(img, 'measure_mask_debug_u8')
    mp, keep = _mask_ptr(mask, width, height, 'measure_mask_debug_u8')
    f, d = SubjectFeatures(), Debug()
    rc = lib.sharp_measure_mask_debug_u8(ptr, width, height, stride, mp, float(iso), ctypes.byref(f), ctypes.byref(d))
    try:
        _check(rc, f)
        return f, _debug_dict(d)
    finally:
        lib.sharp_debug_free(ctypes.byref(d))


def measure_mask_ex_u8(img, mask, iso=0.0, exclude=None, flags=MASK_REJECT, tiles_cap=4096):
    """sharp_measure_mask_ex_u8: measure_mask_u8 with occluder rejection (flags MASK_REJECT, MASK_KEEP_ALL) and an
    optional exclusion mask (same shape, > 0 = known not to be the subject) -> (SubjectFeatures, SubjectFeaturesEx,
    list of tile dicts: grid, box (crop px), es_c, es_n, cover, occ_frac, rejected)"""
    lib = load()
    if not hasattr(lib, 'sharp_measure_mask_ex_u8'):
        raise SharpError('this libsharp has no occluder rejection (sharp_measure_mask_ex_u8 missing)')
    ptr, width, height, stride = _gray_ptr(img, 'measure_mask_ex_u8')
    mp, keep = _mask_ptr(mask, width, height, 'measure_mask_ex_u8')
    xp, keepx = _mask_ptr(exclude, width, height, 'measure_mask_ex_u8') if exclude is not None else (None, None)
    f, fx = SubjectFeatures(), SubjectFeaturesEx()
    tl = (MaskTile * tiles_cap)()
    rc = lib.sharp_measure_mask_ex_u8(
        ptr,
        width,
        height,
        stride,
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
    a = np.asarray(rgb)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise SharpError('subject_rgb needs an H x W x 3 uint8 array')
    if a.strides[2] != 1 or a.strides[1] != 3:
        a = np.ascontiguousarray(a)
    height, width = a.shape[:2]
    out = Subject()
    m = np.zeros((height, width), np.uint8)
    mp = m.__array_interface__['data'][0]
    if seed is None:
        rc = lib.sharp_subject_rgb(
            a.__array_interface__['data'][0], width, height, a.strides[0], _box(box), ctypes.byref(out), mp
        )
    else:
        if not hasattr(lib, 'sharp_subject_rgb_seeded'):
            raise SharpError('this libsharp has no seeded subject finder (sharp_subject_rgb_seeded missing)')
        sp, keep = _mask_ptr(seed, width, height, 'subject_rgb')
        rc = lib.sharp_subject_rgb_seeded(
            a.__array_interface__['data'][0], width, height, a.strides[0], _box(box), sp, ctypes.byref(out), mp
        )
    _check(rc, out)
    return out, m


def subject_rgb_hybrid(rgb, box, seed, cam=None):
    """sharp_subject_rgb_hybrid: the seeded finder with the AF-box finder's mask `cam` (None, or an H x W mask,
    > 0 = subject) as a check against thin occluders -> (Subject, H x W uint8 mask, how: 1 when cam was used)"""
    import numpy as np

    lib = load()
    if not hasattr(lib, 'sharp_subject_rgb_hybrid'):
        raise SharpError('this libsharp has no hybrid subject finder (sharp_subject_rgb_hybrid missing)')
    a = np.asarray(rgb)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise SharpError('subject_rgb_hybrid needs an H x W x 3 uint8 array')
    if a.strides[2] != 1 or a.strides[1] != 3:
        a = np.ascontiguousarray(a)
    height, width = a.shape[:2]
    sp, keep = _mask_ptr(seed, width, height, 'subject_rgb_hybrid')
    cp, keep2 = (None, None) if cam is None else _mask_ptr(cam, width, height, 'subject_rgb_hybrid')
    out = Subject()
    how = ctypes.c_int(0)
    m = np.zeros((height, width), np.uint8)
    rc = lib.sharp_subject_rgb_hybrid(
        a.__array_interface__['data'][0],
        width,
        height,
        a.strides[0],
        _box(box),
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
    ai = img.__array_interface__
    if ai['typestr'] != '<f4' or len(ai['shape']) != 2:
        raise SharpError('measure_debug_f32 needs a 2-D float32 array')
    height, width = ai['shape']
    strides = ai.get('strides')
    if strides is not None and strides[1] != 4:
        raise SharpError('measure_debug_f32 needs unit column stride')
    stride = width if strides is None else strides[0] // 4
    return _measure_debug(load().sharp_measure_debug_f32, ai['data'][0], width, height, stride, box, iso)


def measure_jpeg(jpg, box, iso=0.0):
    f = Features()
    return _check(load().sharp_measure_jpeg(jpg, len(jpg), _box(box), float(iso), ctypes.byref(f)), f)


def jpeg_size(jpg):
    w, h = ctypes.c_int(), ctypes.c_int()
    _check(load().sharp_jpeg_size(jpg, len(jpg), ctypes.byref(w), ctypes.byref(h)), None)
    return w.value, h.value


def jpeg_luma(jpg, region):
    """uint8 grey plane of region (x0, y0, x1, y1) of the JPEG bytes jpg, the pixels of turbojpeg's TJPF_GRAY"""
    import numpy as np

    x0, y0, x1, y1 = (int(v) for v in region)
    out = np.empty((max(0, y1 - y0), max(0, x1 - x0)), np.uint8)
    _check(load().sharp_jpeg_luma_u8(jpg, len(jpg), x0, y0, x1, y1, out.ctypes.data, out.shape[1]), None)
    return out


def measure_cr3(path, box, iso=0.0):
    f = Features()
    return _check(load().sharp_measure_cr3(os.fsencode(path), _box(box), float(iso), ctypes.byref(f)), f)


def cr3_jpeg(path, read=True):
    """(offset, size, bytes or None) of the full-size JPEG embedded in a CR3"""
    lib = load()
    off, sz, buf = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_void_p()
    rc = lib.sharp_cr3_jpeg(os.fsencode(path), ctypes.byref(off), ctypes.byref(sz), ctypes.byref(buf) if read else None)
    _check(rc, None)
    data = None
    if read:
        data = ctypes.string_at(buf.value, sz.value)
        lib.sharp_free(buf)
    return off.value, sz.value, data


def measure_cr3_batch(paths, boxes, isos=None, threads=0):
    """measure many CR3 files with the library's own thread pool; -> list of (rc, Features)"""
    lib = load()
    n = len(paths)
    cp = (ctypes.c_char_p * n)(*[os.fsencode(p) for p in paths])
    cb = (ctypes.c_int * (4 * n))(*[int(round(v)) for b in boxes for v in b])
    ci = None if isos is None else (ctypes.c_float * n)(*[float(v) for v in isos])
    out = (Features * n)()
    rc = (ctypes.c_int * n)()
    lib.sharp_measure_cr3_batch(n, cp, cb, ci, int(threads), out, rc)
    return [(rc[i], out[i]) for i in range(n)]


def _raw_lib():
    lib = load()
    if not hasattr(lib, 'sharp_rawfeat_version') or lib.sharp_rawfeat_version() != RAWFEAT_VERSION:
        raise SharpError('this libsharp has no RAW feature API of version %d' % RAWFEAT_VERSION)
    return lib


def _cfa(cfa):
    c = CFAS.get(cfa, cfa) if isinstance(cfa, str) else cfa
    if c not in (0, 1, 2, 3):
        raise ValueError('cfa must be one of %s or 0..3' % ', '.join(CFAS))
    return c


def _u16_ptr(img, what):
    """(pointer, width, height, row stride in elements, keep-alive) of a 2-D uint16 numpy array"""
    import numpy as np

    a = np.asarray(img)
    if a.ndim != 2 or a.dtype != np.uint16:
        raise ValueError('%s must be a 2-D uint16 array' % what)
    if a.strides[1] != 2 or a.strides[0] % 2:
        a = np.ascontiguousarray(a)
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), a.shape[1], a.shape[0], a.strides[0] // 2, a


def _noise(table):
    if table is None:
        return None, None
    iso, a = [float(v) for v in table[0]], [float(v) for v in table[1]]
    ci, ca = (ctypes.c_double * len(iso))(*iso), (ctypes.c_double * len(a))(*a)
    return RawNoise(min(len(iso), len(a)), ci, ca), (ci, ca)


def raw_noise_table():
    """the built-in a(ISO) table: (iso list, a list)"""
    lib = _raw_lib()
    n = lib.sharp_raw_noise_table(0, None, None)
    iso, a = (ctypes.c_double * n)(), (ctypes.c_double * n)()
    lib.sharp_raw_noise_table(n, iso, a)
    return list(iso), list(a)


def raw_noise_a(iso, table=None):
    """a(ISO) of the noise model; table = (iso list, a list) or None for the built-in one"""
    t, _keep = _noise(table)
    return _raw_lib().sharp_raw_noise_a(float(iso), None if t is None else ctypes.byref(t))


def raw_ob_variance(ob, cfa):
    """read-noise variance of the R, G1, G2, B planes of an optical-black strip (2-D uint16 array)"""
    lib = _raw_lib()
    ptr, w, h, st, _keep = _u16_ptr(ob, 'ob')
    v = (ctypes.c_double * 4)()
    rc = lib.sharp_raw_ob_variance(ptr, w, h, st, _cfa(cfa), v)
    if rc != 0:
        raise SharpError('sharp_raw_ob_variance: %s' % ERRORS.get(rc, rc))
    return list(v)


def raw_lum_features(win, cfa, black, ob_var, iso, table=None, threads=1):
    """lum_r2post, lum_z2_log10 and diagnostics of a Bayer window (2-D uint16 array; cfa of its top-left
    pixel, 'RGGB'.. or 0..3; black and ob_var per plane R, G1, G2, B). -> (rc, RawFeat); rc -3 (window
    under 8 x 8) gives NaN features, other errors raise SharpError"""
    lib = _raw_lib()
    ptr, w, h, st, _keep = _u16_ptr(win, 'win')
    if isinstance(black, (int, float)):
        black = (black,) * 4
    t, _keep2 = _noise(table)
    out = RawFeat()
    rc = lib.sharp_raw_lum_features(
        ptr,
        w,
        h,
        st,
        _cfa(cfa),
        (ctypes.c_double * 4)(*[float(v) for v in black]),
        (ctypes.c_double * 4)(*[float(v) for v in ob_var]),
        float(iso),
        None if t is None else ctypes.byref(t),
        int(threads),
        ctypes.byref(out),
    )
    if rc not in (0, -3):
        raise SharpError('sharp_raw_lum_features: %s' % ERRORS.get(rc, rc))
    return rc, out


def raw_denoise_grey(win, cfa, black, gain, ob_var, iso, table=None, threads=1, **params):
    """RAW denoiser (sharp_raw_denoise_grey): Bayer window (2-D uint16 array, at least 64 x 64; cfa of its top-left pixel)
    -> (float32 grey mosaic above black times gain, DnInfo). black, gain and ob_var per plane R, G1, G2, B.
    params: fields of sharp_dn_params (est and gain may be given by name, see DN_EST, DN_GAIN; the filter's
    gain form is `form=`, since `gain` is the white-balance gain)."""
    import numpy as np

    lib = load()
    if not hasattr(lib, 'sharp_denoise_version') or lib.sharp_denoise_version() != DENOISE_VERSION:
        raise SharpError('this libsharp has no RAW denoiser of version %d' % DENOISE_VERSION)
    ptr, w, h, st, _keep = _u16_ptr(win, 'win')
    if isinstance(black, (int, float)):
        black = (black,) * 4
    par = DnParams()
    lib.sharp_dn_params_default(ctypes.byref(par))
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
    info = DnInfo()
    d4 = ctypes.c_double * 4
    rc = lib.sharp_raw_denoise_grey(
        ptr,
        w,
        h,
        st,
        _cfa(cfa),
        d4(*[float(v) for v in black]),
        d4(*[float(v) for v in gain]),
        d4(*[float(v) for v in ob_var]),
        float(iso),
        None if t is None else ctypes.byref(t),
        ctypes.byref(par),
        int(threads),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        w,
        ctypes.byref(info),
    )
    if rc != 0:
        raise SharpError('sharp_raw_denoise_grey: %s' % ERRORS.get(rc, rc))
    return out, info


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
