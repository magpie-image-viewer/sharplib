# SPDX-License-Identifier: GPL-3.0-or-later
"""Cases and ABI adapters of tools/parity.py: the fixed inputs and one function per exported entry point of libsharp.

Prototype-grade research tool, not part of the library build. Reference outputs live in
$MAGPIE_DATA/parity/sharplib/ and the cached inputs in $MAGPIE_DATA/parity/inputs/, never in the repository.

Structure. A case is `fn(adapter) -> {field name: numpy array, bytes or number}`. The case functions call only the
adapter (class Abi3 below, `ADAPTERS[abi]`), never the library, so a later adapter for another ABI with the same
method names runs the same cases unchanged. An adapter method takes numpy arrays and plain numbers and returns a dict
of numpy arrays: the return code as `rc`, every field of the result structure (timing fields left out, they are not
deterministic) and the output buffers.

Inputs (made once, cached; `inputs.json` is made by the Magpie parity inputs task):
  * f100: the first 12 CR3 files of the f100 test set, with the AF box Magpie wrote for each (frames.csv af_boxes);
  * the pan burst: the first 6 CR3 files of the burst R52_0142 onwards, 1/4 and 1/8 scale grey frames and chroma;
  * RAW windows: 1024 x 1024 Bayer windows of three f100 frames, decoded with the reference crxfast
    (decode_window), plus an optical-black strip of each. They are cached; crxfast is needed only to build the cache
    (CRXFAST_PY = folder of crxfast.py, CRXFAST_LIB = libcrxfast file; both default to $MAGPIE_DATA/build/ref/...).
JPEG decodes of the inputs use Pillow (libjpeg DCT scaling), whose output is fixed once cached: the embedded JPEG of a
CR3 comes from the library under test the first time (sharp_cr3_jpeg) and is stored as a file; `cr3_jpeg` re-extracts
it on every run and compares its hash, so a broken extractor shows up there.

Box convention found in Magpie (field/meta.py af_boxes, field/fastframe.py): a box is (x0, y0, x1, y1) in pixels of the
full-size embedded JPEG (img_w x img_h of the frame, 8192 x 5464 on the R5 II), rounded to ints, x1 and y1 exclusive
(half-open: width = x1 - x0, like sharp.h). frames.csv holds a single-box frame as 'x0,y0,x1,y1' and several boxes
joined by ';' (only the first twelve single-box frames are used here). Before sharp_measure_u8 / _f32 Magpie decodes the
grey region of the box plus a 32 px margin, clipped to the image, with the origin rounded down to an even pixel, and
shifts the box into that crop (the same mapping is used here: `crop`, `cbox`). sharp_measure_jpeg / _cr3 take the box
in full-image pixels. The subject finder gets a colour decode at DCT scale 1/4 of the region around the box and the
box divided by 4 (rounded outwards) in that region (`rgb`, `rbox`).
"""

import ctypes as C
import hashlib
import io
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _paths

# ---------------------------------------------------------------------------------------------- structures
_NP = {C.c_int: np.int32, C.c_float: np.float32, C.c_double: np.float64, C.c_uint8: np.uint8, C.c_int32: np.int32}
_T = {'i': C.c_int, 'f': C.c_float, 'd': C.c_double, 'u8': C.c_uint8, 'p': C.c_void_p, 'z': C.c_size_t, 'q': C.c_int64}
_STRUCTS = {}


def _struct(name, spec):
    """Structure class from 'type:name' tokens ('i[4]:box' is an array; a type that is a known structure name nests)"""
    fields = []
    for tok in spec.split():
        t, n = tok.split(':')
        cnt = 0
        if t.endswith(']'):
            t, c = t[:-1].split('[')
            cnt = int(c)
        base = _STRUCTS[t] if t in _STRUCTS else _T[t]
        fields.append((n, base * cnt if cnt else base))
    cls = type(name, (C.Structure,), {'_fields_': fields})
    _STRUCTS[name] = cls
    return cls


Features = _struct(
    'Features',
    'i:version i:crop_w i:crop_h i[4]:box f:noise_sigma f:es_q50 f:es_q75 f:es_max i:tiles i:tiles_total i:edge_px '
    'f:hf_snr f:hp_snr f:band_energy f:hp_energy f:ob_med f:ob_q25 f:ob_q75 i:ob_n i:ob_cand f:p_sharp i:level f:ms '
    'f:noise_ref f:es_n50 f:es_n75 i:tiles_n f:hf_n f:hp_n f:es_c50 f:es_c75 i:tiles_c '
    'f:tx i:tx_ok f:tx_s f:p_tex',
)
Features._keys = {'level': 'band'}  # the C field is `level` since ABI 4; the references keep the ABI 3 key `band`
Model = _struct(
    'Model',
    'f:b0 f:b_es f:b_hf f:b_hp f:b_ob f:b_iso f:ob_missing f:t_sharp f:t_likely f:t_unsure f:ob_soft i:ob_min_n '
    'i:kind f:b_es2',
)
DebugTile = _struct('DebugTile', 'i:offset i:x0 i:y0 i:x1 i:y1 i:cand_c i:cand_n f:es_c f:es_n')
DebugPoint = _struct('DebugPoint', 'f:x f:y f:sigma f:weight f:ratio f:amp i:pass')
Debug = _struct(
    'Debug',
    'i:version i:isa i:x0 i:y0 i:w i:h i[4]:box p:crop f:noise_ref f:noise_sigma f[5]:grain_energy '
    'f[5]:grain_measured f[5]:grain_limit i:block i:blocks_x i:blocks_y p:block_sigma p:block_range p:block_grey '
    'p:block_used f:block_range_thr i:grain_w i:grain_h p:grain_sigma i:tile i:cell i:n_off i[8]:offsets '
    'f[8]:es_c50_off f[8]:es_n50_off i[8]:tiles_c_off i[8]:tiles_n_off i:n_tiles p:tiles p:edge_c p:edge_n '
    'i:n_points p:points f:ob_amin f:ob_rstep f[3]:tex_energy f[3]:tex_grain i:tex_fallback Model:model f:iso f:z '
    'f:t_b0 f:t_es f:t_es2 f:t_hf f:t_hp f:t_ob f:t_iso i:ob_imputed f:es f:es2 f:hf f:hp Features:features '
    'i:n_grid i[16]:grid_x i[16]:grid_y f[16]:grid_es_c50 f[16]:grid_es_n50 i[16]:grid_tiles_c i[16]:grid_tiles_n',
)
Subject = _struct('Subject', 'i[4]:box f:conf i:area f:ms')
SubjectFeatures = _struct(
    'SubjectFeatures',
    'f:es_c50_best f:es_n50_best f:ob_q25_best f:es_c50_all f:es_n50_all f:ob_q25_all i:tiles_q i:tiles_total '
    'i[4]:zone f:ms',
)
SubjectFeaturesEx = _struct(
    'SubjectFeaturesEx',
    'f:es_c50_all_raw f:es_n50_all_raw f:ob_q25_all_raw i:tiles_q_raw i:tiles_measured i:tiles_rejected i:n_tiles '
    'f:reject_ms i[8]:reserved',
)
MaskTile = _struct('MaskTile', 'i:grid i[4]:box f:es_c f:es_n f:cover f:occ_frac i:rejected')
Blob = _struct('Blob', 'p:data z:size q:offset')  # the header of sharp_cr3_jpeg's result; layout check only
RawNoise = _struct('RawNoise', 'i:n p:iso p:a')
RawFeat = _struct(
    'RawFeat',
    'i:version i:width i:height d:lum_r2post d:lum_z2_log10 d:z_b2 d:z_ref d:s_b2 d:s_ref d:r2 d:n_b2 d:n_ref '
    'd[4]:mean d[4]:noise d:a d:w2 d:fft_ms d:total_ms d[8]:reserved',
)
DnParams = _struct(
    'DnParams',
    'i:est i:gain i:mono i:smooth i:calib i:dc i:sectors i[5]:reserved_i d:k_sig d:nscale d:taper d:wmin '
    'd[4]:reserved_d',
)
DnInfo = _struct(
    'DnInfo',
    'i:version i:width i:height i:tiles_x i:tiles_y i:threads d:kappa d:kappa_used d[16]:ring_p d[16]:ring_c '
    'd[16]:ring_c12 d[16]:ring_w d:a d:stats_ms d:filter_ms d:total_ms d[8]:reserved',
)
MhParams = _struct('MhParams', 'i:block i:step i:hyps i:jitter f:ncc_min f:margin')
MhInfo = _struct(
    'MhInfo',
    'i:nx i:ny f:grid_x0 f:grid_y0 f:grid_step i:block i:nh i:dom i[8]:hyp_dx i[8]:hyp_dy i[8]:votes i:fg i:ok f:ms',
)
KltParams = _struct(
    'KltParams',
    'i:reduce i:cell i:win i:levels f:min_eig f:fb_max f:res_max i:seeds i:try_all i:ransac f:tau0 f:tau_rel i:edge '
    'i:hwin i:min_steps f:vmin f:outfrac f:link f:link_dv i:min_pts f:max_area i:gap',
)
KltInfo = _struct('KltInfo', 'i:frames i:tracks i:blobs f:ms_track f:ms_blobs')
KltStep = _struct('KltStep', 'f[6]:a f:bgx f:bgy i:ok i:npts i:ninl i:nseed f[4]:seed_x f[4]:seed_y f:ms')
KltBlob = _struct('KltBlob', 'i:frame i:id f:x0 f:y0 f:x1 f:y1 i:npts f:vx f:vy f:ax f:ay i:age i:life i:held')
PdiffParams = _struct(
    'PdiffParams',
    'i:pan_reduce i:hyps f:pan_min_z f:eps f:k_sig f:r_floor i:cell f:cell_frac i:min_cells f:blob_gate i:blob_gap '
    'f:feat_gate f:gate f:gate_grow i:pick f:neigh f:str_frac f:str_ema i:lost_n f:size_smooth f:size_lo f:size_hi '
    'f:merge_max f:area_lo f:area_hi f:reacq_lo f:reacq_hi f:vel_smooth i:keep_maps i:map_div i:min3 f:nmin '
    'f:size_cap f:exit_x f:exit_tol f:exit_reacq',
)
PdiffInfo = _struct('PdiffInfo', 'i:frames i:blobs i:targets i:map_w i:map_h f:ms_pan f:ms_resid f:ms_blobs f:ms_assoc')
PdiffFrame = _struct(
    'PdiffFrame',
    'f:pan_x f:pan_y f:pan_z i:nhyp i:hyp f[4]:hyp_x f[4]:hyp_y f[4]:hyp_res f:level f:med f:mad i:nblobs',
)
PdiffBlob = _struct(
    'PdiffBlob',
    'i:frame i:id f:x0 f:y0 f:x1 f:y1 i:area f:mean_res f:cx f:cy f:vx f:vy i:age i:has_feat f[2]:feat',
)
PdiffTarget = _struct('PdiffTarget', 'i:track i:frame i:state i:id f:x0 f:y0 f:x1 f:y1 i:nmerge')
CrawlRes = _struct('CrawlRes', 'f[4]:box f:conf f:area f:seed_area f:iou f:cover f[3]:rgb f[3]:ring f:ms')
DefocusParams = _struct(
    'DefocusParams',
    'f:noise_sigma i:step i:max_level f:snr_min f:fill_ss f:fill_sr i:fill_iters f:conf_k f:s_max f:s_min_coarse '
    'i:min_neigh f:noise_q i:method i:rr_win f:rr_amin f:rr_lo f:rr_hi f:rr_gsnr',
)
DefocusInfo = _struct('DefocusInfo', 'i:gw i:gh i:points i[6]:points_level f:noise_sigma f[6]:noise_level f:ms')
DefocusCue = _struct('DefocusCue', 'p:map i:dw i:dh f[4]:rect f:w f:a f:pw f:lo f:hi f:flat f:margin f:found')


def sdict(s, prefix=''):
    """structure -> {name: numpy array of the field's C type}; timing fields, reserved fields and pointers are left out"""
    out = {}
    keys = getattr(s, '_keys', {})
    for name, typ in s._fields_:
        if name.startswith(('reserved', 'ms_')) or name == 'ms' or name.endswith('_ms'):
            continue
        if typ is C.c_void_p:
            continue
        v = getattr(s, name)
        if name == 'version' and type(s) is Features:
            v = 3  # ABI 4 stores SHARP_ABI_VERSION here; the references keep the ABI 3 value
        key = prefix + keys.get(name, name)
        if issubclass(typ, C.Structure):
            out.update(sdict(v, prefix + name + '.'))
        elif issubclass(typ, C.Array):
            out[key] = np.array(v[:], dtype=_NP[typ._type_])
        else:
            out[key] = np.array(v, dtype=_NP[typ])
    return out


def sfill(s, d):
    """set the fields of structure s that are keys of d (numbers, or sequences for array fields)"""
    keys = getattr(s, '_keys', {})
    for name, typ in s._fields_:
        key = keys.get(name, name)
        if key not in d or typ is C.c_void_p:
            continue
        v = d[key]
        if issubclass(typ, C.Array):
            v = np.asarray(v).reshape(-1)
            for i in range(len(typ())):
                getattr(s, name)[i] = v[i].item()
        else:
            setattr(s, name, np.asarray(v).item())
    return s


def struct_columns(cls, ptr, n, prefix=''):
    """array of n structures at address ptr -> {field: array with one row per structure}"""
    if not ptr or n <= 0:
        return {prefix + 'n': np.int32(0)}
    arr = (cls * n).from_address(ptr)
    rows = [sdict(arr[i]) for i in range(n)]
    out = {prefix + k: np.stack([r[k] for r in rows]) for k in rows[0]}
    out[prefix + 'n'] = np.int32(n)
    return out


def _copy(ptr, ctype, shape):
    """copy of the library's buffer at ptr as a numpy array (empty when the pointer is NULL)"""
    n = int(np.prod(shape))
    if not ptr or n <= 0:
        return np.zeros(0, _NP[ctype])
    return np.ctypeslib.as_array(C.cast(ptr, C.POINTER(ctype)), shape=(n,)).reshape(shape).copy()


# ---------------------------------------------------------------------------------------------- signatures
# restype, argument codes: i int, f float, d double, p pointer, s ptrdiff_t, z size_t, c char* (bytes)
_CODE = {
    'i': C.c_int,
    'f': C.c_float,
    'd': C.c_double,
    'p': C.c_void_p,
    's': C.c_ssize_t,
    'z': C.c_size_t,
    'c': C.c_char_p,
}
SIGS = {
    'sharp_version': ('i', ''),
    'sharp_debug_version': ('i', ''),
    'sharp_motion_version': ('i', ''),
    'sharp_klt_version': ('i', ''),
    'sharp_pdiff_version': ('i', ''),
    'sharp_defocus_version': ('i', ''),
    'sharp_denoise_version': ('i', ''),
    'sharp_rawfeat_version': ('i', ''),
    'sharp_isa_name': ('c', 'i'),
    'sharp_isa_available': ('i', 'i'),
    'sharp_get_isa': ('i', ''),
    'sharp_set_isa': ('i', 'i'),
    'sharp_model_default': ('v', 'p'),
    'sharp_model_legacy': ('v', 'p'),
    'sharp_model_get': ('v', 'p'),
    'sharp_model_set': ('v', 'p'),
    'sharp_classify': ('v', 'p f'),
    'sharp_band_name': ('c', 'i'),
    'sharp_measure_u8': ('i', 'p i i s p f p'),
    'sharp_measure_f32': ('i', 'p i i s p f p'),
    'sharp_measure_jpeg': ('i', 'p z p f p'),
    'sharp_jpeg_size': ('i', 'p z p p'),
    'sharp_jpeg_luma_u8': ('i', 'p z i i i i p s'),
    'sharp_measure_cr3': ('i', 'c p f p'),
    'sharp_cr3_jpeg': ('i', 'c p p p'),
    'sharp_free': ('v', 'p'),
    'sharp_measure_cr3_batch': ('i', 'i p p p i p p'),
    'sharp_measure_debug_u8': ('i', 'p i i s p f p p'),
    'sharp_measure_debug_f32': ('i', 'p i i s p f p p'),
    'sharp_debug_free': ('v', 'p'),
    'sharp_subject_rgb': ('i', 'p i i s p p p'),
    'sharp_subject_rgb_seeded': ('i', 'p i i s p p p p'),
    'sharp_subject_rgb_hybrid': ('i', 'p i i s p p p p p p'),
    'sharp_measure_mask_u8': ('i', 'p i i s p f p'),
    'sharp_measure_mask_debug_u8': ('i', 'p i i s p f p p'),
    'sharp_measure_mask_ex_u8': ('i', 'p i i s p p f i p p p i p'),
    'sharp_raw_noise_table': ('i', 'i p p'),
    'sharp_raw_noise_a': ('d', 'd p'),
    'sharp_raw_ob_variance': ('i', 'p i i s i p'),
    'sharp_raw_lum_features': ('i', 'p i i s i p p d p i p'),
    'sharp_dn_params_default': ('v', 'p'),
    'sharp_raw_denoise_grey': ('i', 'p i i s i p p p d p p i p s p'),
    'sharp_track_match': ('i', 'p i i s p i i s p s f f f f p i p'),
    'sharp_track_peaks': ('i', 'p i i s p i i s p s f f f f p i i p'),
    'sharp_mh_params_default': ('v', 'p'),
    'sharp_motion_mh': ('i', 'p p i i s p p p p p p'),
    'sharp_klt_params_default': ('v', 'p'),
    'sharp_klt_open': ('i', 'i i p p'),
    'sharp_klt_push': ('i', 'p p s'),
    'sharp_klt_finish': ('i', 'p p'),
    'sharp_klt_get': ('i', 'p p p p p p p'),
    'sharp_klt_close': ('v', 'p'),
    'sharp_pdiff_params_default': ('v', 'p'),
    'sharp_pdiff_open': ('i', 'i i p p'),
    'sharp_pdiff_threads': ('i', 'p i'),
    'sharp_pdiff_push': ('i', 'p p s p p i i s'),
    'sharp_pdiff_seed': ('i', 'p i p'),
    'sharp_pdiff_seed_auto': ('i', 'p p'),
    'sharp_pdiff_finish': ('i', 'p p'),
    'sharp_pdiff_get': ('i', 'p p p p'),
    'sharp_pdiff_map': ('i', 'p i p s'),
    'sharp_pdiff_residual': ('i', 'p i p s'),
    'sharp_pdiff_close': ('v', 'p'),
    'sharp_crawl_at': ('i', 'p i i s p i i p f f i p p i i'),
    'sharp_crawl_at_dfx': ('i', 'p i i s p i i p f f i p p p i i'),
    'sharp_defocus_params_default': ('v', 'p'),
    'sharp_defocus_map_u8': ('i', 'p i i s p p p p p'),
    'sharp_defocus_cue_default': ('v', 'p'),
    'sharp_subject_dfx_rgb': ('i', 'p i i s p p p p p p'),
}


def _p(a):
    """address of a numpy array's first element (None passes NULL)"""
    return None if a is None else a.ctypes.data


def _sref(s):
    return C.addressof(s)


def _contig(a, dtype):
    return np.ascontiguousarray(a, dtype=dtype)


def _rowstride(a):
    """row stride of a 2-D numpy view in elements (negative for a flipped view)"""
    return a.strides[0] // a.itemsize


def _box(b):
    return (C.c_int * 4)(*[int(v) for v in b])


def _fbox(b):
    return (C.c_float * 4)(*[float(v) for v in b])


class Abi3:
    """ABI 3 adapter (sharp_version() == 3): numpy in, numpy out, one method per export (or per group of one call)"""

    def __init__(self, lib):
        self.lib = lib
        for name, (res, args) in SIGS.items():
            if not hasattr(lib, name):
                continue
            fn = getattr(lib, name)
            fn.restype = None if res == 'v' else _CODE[res]
            fn.argtypes = [_CODE[c] for c in args.split()]

    # ---- constants, isa, model
    def set_isa(self, isa):
        """force the isa path (0 scalar, 1 avx2, 2 avx512); False when the CPU cannot run it"""
        if not self.lib.sharp_isa_available(isa):
            return False
        r = self.lib.sharp_set_isa(isa)
        if r != isa:
            sys.exit(f'sharp_set_isa({isa}) returned {r}')
        return True

    def versions(self):
        L = self.lib
        out = {}
        for n in ('', 'debug_', 'motion_', 'klt_', 'pdiff_', 'defocus_', 'denoise_', 'rawfeat_'):
            out[(n or 'sharp_') + 'version'] = np.int32(getattr(L, f'sharp_{n}version')())
        out['get_isa'] = np.int32(L.sharp_get_isa())
        for i in range(4):
            out[f'isa_name_{i}'] = L.sharp_isa_name(i) or b'<null>'
        return out

    def model(self, which):
        """'default', 'legacy' or 'get' -> the model fields"""
        m = Model()
        getattr(self.lib, f'sharp_model_{which}')(_sref(m))
        return sdict(m)

    def model_set(self, d):
        m = sfill(Model(), d)
        self.lib.sharp_model_set(_sref(m))

    def classify(self, feat, iso):
        """feature dict (as returned by measure_*) and ISO -> the dict with p_sharp and band refilled"""
        f = sfill(Features(), feat)
        self.lib.sharp_classify(_sref(f), iso)
        return sdict(f)

    def band_name(self, band):
        return self.lib.sharp_band_name(band) or b'<null>'

    # ---- box measurement
    def _measure(self, fn, img, box, iso):
        a = np.asarray(img)
        f = Features()
        b = _box(box)
        rc = fn(_p(a), a.shape[1], a.shape[0], _rowstride(a), C.addressof(b), iso, _sref(f))
        return dict(rc=np.int32(rc), **sdict(f))

    def measure_u8(self, img, box, iso):
        return self._measure(self.lib.sharp_measure_u8, img, box, iso)

    def measure_f32(self, img, box, iso):
        return self._measure(self.lib.sharp_measure_f32, img, box, iso)

    def _debug(self, fn, img, box, iso):
        a = np.asarray(img)
        f, d = Features(), Debug()
        b = _box(box)
        rc = fn(_p(a), a.shape[1], a.shape[0], _rowstride(a), C.addressof(b), iso, _sref(f), _sref(d))
        out = dict(rc=np.int32(rc), **sdict(f))
        out.update({'dbg.' + k: v for k, v in self._debug_dict(d).items()})
        self._dfree(d)
        return out

    def _dfree(self, d):
        self.lib.sharp_debug_free(_sref(d))

    def _debug_dict(self, d):
        out = sdict(d)
        w, h, bx, by = d.w, d.h, d.blocks_x, d.blocks_y
        out['crop'] = _copy(d.crop, C.c_float, (h, w))
        for n in ('block_sigma', 'block_range', 'block_grey'):
            out[n] = _copy(getattr(d, n), C.c_float, (by, bx))
        out['block_used'] = _copy(d.block_used, C.c_uint8, (by, bx))
        out['grain_sigma'] = _copy(d.grain_sigma, C.c_float, (d.grain_h, d.grain_w))
        out['edge_c'] = _copy(d.edge_c, C.c_uint8, (h, w))
        out['edge_n'] = _copy(d.edge_n, C.c_uint8, (h, w))
        out.update(struct_columns(DebugTile, d.tiles, d.n_tiles, 'tiles.'))
        out.update(struct_columns(DebugPoint, d.points, d.n_points, 'points.'))
        return out

    def measure_debug_u8(self, img, box, iso):
        return self._debug(self.lib.sharp_measure_debug_u8, img, box, iso)

    def measure_debug_f32(self, img, box, iso):
        return self._debug(self.lib.sharp_measure_debug_f32, img, box, iso)

    # ---- JPEG and CR3
    def measure_jpeg(self, jpeg, box, iso):
        buf = np.frombuffer(jpeg, np.uint8)
        f = Features()
        b = _box(box)
        rc = self.lib.sharp_measure_jpeg(_p(buf), buf.size, C.addressof(b), iso, _sref(f))
        return dict(rc=np.int32(rc), **sdict(f))

    def jpeg_size(self, jpeg):
        buf = np.frombuffer(jpeg, np.uint8)
        w, h = C.c_int(), C.c_int()
        rc = self.lib.sharp_jpeg_size(_p(buf), buf.size, C.addressof(w), C.addressof(h))
        return {'rc': np.int32(rc), 'width': np.int32(w.value), 'height': np.int32(h.value)}

    def jpeg_luma(self, jpeg, region, pad=0):
        """luma of [x0, x1) x [y0, y1) into a zeroed buffer whose row stride is width + pad"""
        x0, y0, x1, y1 = region
        buf = np.frombuffer(jpeg, np.uint8)
        w, h = max(x1 - x0, 1), max(y1 - y0, 1)
        out = np.zeros((h, w + pad), np.uint8)
        rc = self.lib.sharp_jpeg_luma_u8(_p(buf), buf.size, x0, y0, x1, y1, _p(out), w + pad)
        return {'rc': np.int32(rc), 'luma': out}

    def measure_cr3(self, path, box, iso):
        f = Features()
        b = _box(box)
        rc = self.lib.sharp_measure_cr3(os.fsencode(path), C.addressof(b), iso, _sref(f))
        return dict(rc=np.int32(rc), **sdict(f))

    def cr3_jpeg_bytes(self, path):
        """the embedded JPEG of a CR3 as bytes (None on failure)"""
        off, size, buf = C.c_uint64(), C.c_uint64(), C.c_void_p()
        rc = self.lib.sharp_cr3_jpeg(os.fsencode(path), C.addressof(off), C.addressof(size), C.addressof(buf))
        if rc != 0 or not buf.value:
            return None
        data = C.string_at(buf.value, size.value)
        self.lib.sharp_free(buf.value)
        return data

    def cr3_jpeg(self, path):
        """offset, size and sha256 of the embedded JPEG; also offset and size alone (buf NULL)"""
        off, size, buf = C.c_uint64(), C.c_uint64(), C.c_void_p()
        rc = self.lib.sharp_cr3_jpeg(os.fsencode(path), C.addressof(off), C.addressof(size), C.addressof(buf))
        out = {'rc': np.int32(rc), 'offset': np.uint64(off.value), 'size': np.uint64(size.value)}
        if buf.value:
            out['sha256'] = np.frombuffer(hashlib.sha256(C.string_at(buf.value, size.value)).digest(), np.uint8)
            self.lib.sharp_free(buf.value)
        off2, size2 = C.c_uint64(), C.c_uint64()
        out['rc_nobuf'] = np.int32(
            self.lib.sharp_cr3_jpeg(os.fsencode(path), C.addressof(off2), C.addressof(size2), None)
        )
        out['offset_nobuf'], out['size_nobuf'] = np.uint64(off2.value), np.uint64(size2.value)
        return out

    def measure_cr3_batch(self, paths, boxes, isos, threads):
        n = len(paths)
        arr = (C.c_char_p * n)(*[os.fsencode(p) for p in paths])
        bx = _contig(boxes, np.int32).reshape(n, 4)
        iso = _contig(isos, np.float32)
        out = (Features * n)()
        rc = np.zeros(n, np.int32)
        ok = self.lib.sharp_measure_cr3_batch(n, C.addressof(arr), _p(bx), _p(iso), threads, C.addressof(out), _p(rc))
        res = {'ok': np.int32(ok), 'rc': rc}
        rows = [sdict(out[i]) for i in range(n)]
        res.update({k: np.stack([r[k] for r in rows]) for k in rows[0]})
        return res

    # ---- subject finder
    def _subject(self, call, rgb, box, extra):
        a = _contig(rgb, np.uint8)
        h, w = a.shape[:2]
        s = Subject()
        mask = np.zeros((h, w), np.uint8)
        b = _box(box)
        rc = call(a, w, h, b, s, mask, extra)
        return dict(rc=np.int32(rc), mask=mask, **sdict(s))

    def subject_rgb(self, rgb, box, stride_pad=0):
        a = _contig(rgb, np.uint8)
        h, w = a.shape[:2]
        s = Subject()
        mask = np.zeros((h, w), np.uint8)
        b = _box(box)
        stride = 3 * w + stride_pad
        if stride_pad:  # a padded copy, to exercise the row stride
            buf = np.zeros((h, stride), np.uint8)
            buf[:, : 3 * w] = a.reshape(h, 3 * w)
            a = buf
        rc = self.lib.sharp_subject_rgb(_p(a), w, h, stride, C.addressof(b), _sref(s), _p(mask))
        return dict(rc=np.int32(rc), mask=mask, **sdict(s))

    def subject_rgb_neg_stride(self, rgb, box):
        """a negative row stride is not accepted by the subject finders: returns the return code"""
        a = _contig(rgb, np.uint8)
        h, w = a.shape[:2]
        s = Subject()
        b = _box(box)
        last = a.ctypes.data + (h - 1) * 3 * w
        return {'rc': np.int32(self.lib.sharp_subject_rgb(last, w, h, -3 * w, C.addressof(b), _sref(s), None))}

    def subject_rgb_seeded(self, rgb, box, seed):
        a = _contig(rgb, np.uint8)
        h, w = a.shape[:2]
        s = Subject()
        mask = np.zeros((h, w), np.uint8)
        sd = None if seed is None else _contig(seed, np.uint8)
        b = _box(box)
        rc = self.lib.sharp_subject_rgb_seeded(_p(a), w, h, 3 * w, C.addressof(b), _p(sd), _sref(s), _p(mask))
        return dict(rc=np.int32(rc), mask=mask, **sdict(s))

    def subject_rgb_hybrid(self, rgb, box, seed, cam):
        a = _contig(rgb, np.uint8)
        h, w = a.shape[:2]
        s = Subject()
        mask = np.zeros((h, w), np.uint8)
        sd = None if seed is None else _contig(seed, np.uint8)
        cm = None if cam is None else _contig(cam, np.uint8)
        how = C.c_int(-7)
        b = _box(box)
        rc = self.lib.sharp_subject_rgb_hybrid(
            _p(a), w, h, 3 * w, C.addressof(b), _p(sd), _p(cm), _sref(s), _p(mask), C.addressof(how)
        )
        return dict(rc=np.int32(rc), how=np.int32(how.value), mask=mask, **sdict(s))

    def _cue(self, cue):
        """cue dict (map array plus the DefocusCue fields) -> (structure, keep-alive array) or (None, None)"""
        if cue is None:
            return None, None
        c = sfill(DefocusCue(), cue)
        m = None if cue.get('map') is None else _contig(cue['map'], np.float32)
        if m is not None:
            c.map = m.ctypes.data
            c.dh, c.dw = m.shape
        return c, m

    def subject_dfx_rgb(self, rgb, box, seed, cue):
        a = _contig(rgb, np.uint8)
        h, w = a.shape[:2]
        s = Subject()
        mask = np.zeros((h, w), np.uint8)
        sd = None if seed is None else _contig(seed, np.uint8)
        c, keep = self._cue(cue)
        how = C.c_int(-7)
        b = _box(box)
        rc = self.lib.sharp_subject_dfx_rgb(
            _p(a),
            w,
            h,
            3 * w,
            C.addressof(b),
            _p(sd),
            None if c is None else _sref(c),
            _sref(s),
            _p(mask),
            C.addressof(how),
        )
        del keep
        return dict(rc=np.int32(rc), how=np.int32(how.value), mask=mask, **sdict(s))

    # ---- mask-aware features
    def measure_mask_u8(self, gray, mask, iso):
        g, m = _contig(gray, np.uint8), _contig(mask, np.uint8)
        o = SubjectFeatures()
        rc = self.lib.sharp_measure_mask_u8(_p(g), g.shape[1], g.shape[0], g.shape[1], _p(m), iso, _sref(o))
        return dict(rc=np.int32(rc), **sdict(o))

    def measure_mask_debug_u8(self, gray, mask, iso):
        g, m = _contig(gray, np.uint8), _contig(mask, np.uint8)
        o, d = SubjectFeatures(), Debug()
        rc = self.lib.sharp_measure_mask_debug_u8(
            _p(g), g.shape[1], g.shape[0], g.shape[1], _p(m), iso, _sref(o), _sref(d)
        )
        out = dict(rc=np.int32(rc), **sdict(o))
        out.update({'dbg.' + k: v for k, v in self._debug_dict(d).items()})
        self._dfree(d)
        return out

    def measure_mask_ex_u8(self, gray, mask, exclude, iso, flags, tiles_cap=4096, with_debug=False):
        g, m = _contig(gray, np.uint8), _contig(mask, np.uint8)
        ex = None if exclude is None else _contig(exclude, np.uint8)
        o, e, d = SubjectFeatures(), SubjectFeaturesEx(), Debug()
        tiles = (MaskTile * tiles_cap)() if tiles_cap else None
        rc = self.lib.sharp_measure_mask_ex_u8(
            _p(g),
            g.shape[1],
            g.shape[0],
            g.shape[1],
            _p(m),
            _p(ex),
            iso,
            flags,
            _sref(o),
            _sref(e),
            None if tiles is None else C.addressof(tiles),
            tiles_cap,
            _sref(d) if with_debug else None,
        )
        out = dict(rc=np.int32(rc), **sdict(o))
        out.update({'ex.' + k: v for k, v in sdict(e).items()})
        n = min(e.n_tiles, tiles_cap)
        out.update(struct_columns(MaskTile, C.addressof(tiles) if tiles is not None else 0, n, 'tile.'))
        if with_debug:
            out.update({'dbg.' + k: v for k, v in self._debug_dict(d).items()})
            self._dfree(d)
        return out

    # ---- RAW features and denoiser
    def raw_noise_table(self):
        n = self.lib.sharp_raw_noise_table(0, None, None)
        iso, a = np.zeros(n, np.float64), np.zeros(n, np.float64)
        n2 = self.lib.sharp_raw_noise_table(n, _p(iso), _p(a))
        return {'n': np.int32(n), 'n2': np.int32(n2), 'iso': iso, 'a': a}

    def raw_noise_a(self, iso, table=None):
        """a(ISO) of the built-in table (table None) or of table = (iso array, a array)"""
        if table is None:
            return np.float64(self.lib.sharp_raw_noise_a(iso, None))
        ti, ta = _contig(table[0], np.float64), _contig(table[1], np.float64)
        t = RawNoise(n=len(ti), iso=ti.ctypes.data, a=ta.ctypes.data)
        return np.float64(self.lib.sharp_raw_noise_a(iso, _sref(t)))

    def raw_ob_variance(self, ob, cfa):
        a = _contig(ob, np.uint16)
        var = np.zeros(4, np.float64)
        rc = self.lib.sharp_raw_ob_variance(_p(a), a.shape[1], a.shape[0], a.shape[1], cfa, _p(var))
        return {'rc': np.int32(rc), 'var': var}

    def _noise(self, table):
        if table is None:
            return None, None
        ti, ta = _contig(table[0], np.float64), _contig(table[1], np.float64)
        return RawNoise(n=len(ti), iso=ti.ctypes.data, a=ta.ctypes.data), (ti, ta)

    def raw_lum_features(self, win, cfa, black, ob_var, iso, table=None, threads=1):
        a = _contig(win, np.uint16)
        bl, ov = _contig(black, np.float64), _contig(ob_var, np.float64)
        nz, keep = self._noise(table)
        o = RawFeat()
        rc = self.lib.sharp_raw_lum_features(
            _p(a),
            a.shape[1],
            a.shape[0],
            a.shape[1],
            cfa,
            _p(bl),
            _p(ov),
            iso,
            None if nz is None else _sref(nz),
            threads,
            _sref(o),
        )
        del keep
        return dict(rc=np.int32(rc), **sdict(o))

    def dn_params_default(self):
        p = DnParams()
        self.lib.sharp_dn_params_default(_sref(p))
        return sdict(p)

    def raw_denoise_grey(self, win, cfa, black, gain, ob_var, iso, table=None, params=None, threads=1):
        """params: None (library defaults) or a dict of DnParams fields over the defaults"""
        a = _contig(win, np.uint16)
        bl, gn, ov = _contig(black, np.float64), _contig(gain, np.float64), _contig(ob_var, np.float64)
        nz, keep = self._noise(table)
        par = None
        if params is not None:
            par = DnParams()
            self.lib.sharp_dn_params_default(_sref(par))
            sfill(par, params)
        h, w = a.shape[0] & ~1, a.shape[1] & ~1
        out = np.zeros((h, w), np.float32)
        info = DnInfo()
        rc = self.lib.sharp_raw_denoise_grey(
            _p(a), a.shape[1], a.shape[0], a.shape[1], cfa, _p(bl), _p(gn), _p(ov), iso,
            None if nz is None else _sref(nz), None if par is None else _sref(par), threads, _p(out), w, _sref(info),
        )  # fmt: skip
        del keep
        return dict(rc=np.int32(rc), out=out, **{'info.' + k: v for k, v in sdict(info).items()})

    # ---- tracking
    def track_match(self, img, tmpl, weight, cx, cy, rx, ry, scales):
        im, t = _contig(img, np.uint8), _contig(tmpl, np.uint8)
        wt = None if weight is None else _contig(weight, np.uint8)
        sc = _contig(scales, np.float32)
        out = np.zeros(8, np.float32)
        rc = self.lib.sharp_track_match(
            _p(im), im.shape[1], im.shape[0], im.shape[1], _p(t), t.shape[1], t.shape[0], t.shape[1],
            _p(wt), 0 if wt is None else wt.shape[1], cx, cy, rx, ry, _p(sc), len(sc), _p(out),
        )  # fmt: skip
        return {'rc': np.int32(rc), 'out8': out}

    def track_peaks(self, img, tmpl, weight, cx, cy, rx, ry, scales, k):
        im, t = _contig(img, np.uint8), _contig(tmpl, np.uint8)
        wt = None if weight is None else _contig(weight, np.uint8)
        sc = _contig(scales, np.float32)
        peaks = np.zeros(k * 4, np.float32)
        rc = self.lib.sharp_track_peaks(
            _p(im), im.shape[1], im.shape[0], im.shape[1], _p(t), t.shape[1], t.shape[0], t.shape[1],
            _p(wt), 0 if wt is None else wt.shape[1], cx, cy, rx, ry, _p(sc), len(sc), k, _p(peaks),
        )  # fmt: skip
        return {'rc': np.int32(rc), 'peaks': peaks.reshape(k, 4)}

    def mh_params_default(self):
        p = MhParams()
        self.lib.sharp_mh_params_default(_sref(p))
        return sdict(p)

    def motion_mh(self, a, b, params=None):
        """params: None or a dict of MhParams fields over the defaults; the grid is asked for first (vx = vy = NULL)"""
        A, B = _contig(a, np.uint8), _contig(b, np.uint8)
        par = None
        if params is not None:
            par = MhParams()
            self.lib.sharp_mh_params_default(_sref(par))
            sfill(par, params)
        pp = None if par is None else _sref(par)
        info = MhInfo()
        w, h = A.shape[1], A.shape[0]
        rc0 = self.lib.sharp_motion_mh(_p(A), _p(B), w, h, w, pp, None, None, None, None, _sref(info))
        res = dict(rc_grid=np.int32(rc0), **{'grid.' + k: v for k, v in sdict(info).items()})
        n = max(info.nx * info.ny, 0)
        vx, vy, ncc = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
        hyp = np.zeros(n, np.int8)
        info2 = MhInfo()
        rc = self.lib.sharp_motion_mh(_p(A), _p(B), w, h, w, pp, _p(vx), _p(vy), _p(ncc), _p(hyp), _sref(info2))
        res.update(rc=np.int32(rc), vx=vx, vy=vy, ncc=ncc, hyp=hyp, **sdict(info2))
        return res

    def klt_params_default(self):
        p = KltParams()
        self.lib.sharp_klt_params_default(_sref(p))
        return sdict(p)

    def klt_run(self, frames, params=None):
        """open, push every frame, finish, get; params None or a dict of KltParams fields over the defaults"""
        h, w = frames[0].shape
        par = None
        if params is not None:
            par = KltParams()
            self.lib.sharp_klt_params_default(_sref(par))
            sfill(par, params)
        k = C.c_void_p()
        res = {}
        rc = self.lib.sharp_klt_open(w, h, None if par is None else _sref(par), C.addressof(k))
        res['rc_open'] = np.int32(rc)
        if rc != 0:
            return res
        try:
            res['rc_push'] = np.array(
                [self.lib.sharp_klt_push(k, _p(_contig(f, np.uint8)), w) for f in frames], np.int32
            )
            info = KltInfo()
            res['rc_finish'] = np.int32(self.lib.sharp_klt_finish(k, _sref(info)))
            res.update({'info.' + n: v for n, v in sdict(info).items()})
            nt, nf = info.tracks, info.frames
            x, y, r = (np.zeros(nt * nf, np.float32) for _ in range(3))
            blob = np.zeros(nt * nf, np.int32)
            steps, blobs = (KltStep * max(nf - 1, 1))(), (KltBlob * max(info.blobs, 1))()
            res['rc_get'] = np.int32(
                self.lib.sharp_klt_get(k, _p(x), _p(y), _p(r), _p(blob), C.addressof(steps), C.addressof(blobs))
            )
            res.update(x=x.reshape(nt, nf), y=y.reshape(nt, nf), res=r.reshape(nt, nf), blob=blob.reshape(nt, nf))
            res.update(struct_columns(KltStep, C.addressof(steps), nf - 1, 'step.'))
            res.update(struct_columns(KltBlob, C.addressof(blobs), info.blobs, 'blob.'))
        finally:
            self.lib.sharp_klt_close(k)
        return res

    def pdiff_params_default(self):
        p = PdiffParams()
        self.lib.sharp_pdiff_params_default(_sref(p))
        return sdict(p)

    def pdiff_run(self, frames, params=None, threads=None, seeds=(), auto_seed=False, chroma=None, residual=False):
        """open, (threads), push every frame (chroma: list of (cb, cr) per frame or None), seed, finish, get, map,
        residual (as sha256, sum and max per frame: a float residual of every frame would be the size of the store)"""
        h, w = frames[0].shape
        par = None
        if params is not None:
            par = PdiffParams()
            self.lib.sharp_pdiff_params_default(_sref(par))
            sfill(par, params)
        d = C.c_void_p()
        res = {}
        rc = self.lib.sharp_pdiff_open(w, h, None if par is None else _sref(par), C.addressof(d))
        res['rc_open'] = np.int32(rc)
        if rc != 0:
            return res
        try:
            if threads is not None:
                res['rc_threads'] = np.int32(self.lib.sharp_pdiff_threads(d, threads))
            rcs = []
            for i, f in enumerate(frames):
                g = _contig(f, np.uint8)
                if chroma is None:
                    rcs.append(self.lib.sharp_pdiff_push(d, _p(g), w, None, None, 0, 0, 0))
                else:
                    cb, cr = _contig(chroma[i][0], np.uint8), _contig(chroma[i][1], np.uint8)
                    rcs.append(
                        self.lib.sharp_pdiff_push(d, _p(g), w, _p(cb), _p(cr), cb.shape[1], cb.shape[0], cb.shape[1])
                    )
            res['rc_push'] = np.array(rcs, np.int32)
            if auto_seed:
                bx = np.zeros(4, np.float32)
                res['rc_seed_auto'] = np.int32(self.lib.sharp_pdiff_seed_auto(d, _p(bx)))
                res['seed_auto_box'] = bx
            res['rc_seed'] = np.array(
                [self.lib.sharp_pdiff_seed(d, fr, C.addressof(_fbox(b))) for fr, b in seeds], np.int32
            )
            info = PdiffInfo()
            res['rc_finish'] = np.int32(self.lib.sharp_pdiff_finish(d, _sref(info)))
            res.update({'info.' + n: v for n, v in sdict(info).items()})
            nf, nb, nt = info.frames, info.blobs, info.targets
            fr, bl, tg = (PdiffFrame * max(nf, 1))(), (PdiffBlob * max(nb, 1))(), (PdiffTarget * max(nt * nf, 1))()
            res['rc_get'] = np.int32(self.lib.sharp_pdiff_get(d, C.addressof(fr), C.addressof(bl), C.addressof(tg)))
            res.update(struct_columns(PdiffFrame, C.addressof(fr), nf, 'frame.'))
            res.update(struct_columns(PdiffBlob, C.addressof(bl), nb, 'blob.'))
            res.update(struct_columns(PdiffTarget, C.addressof(tg), nt * nf, 'target.'))
            if info.map_w:
                maps = np.zeros((nf, info.map_h, info.map_w), np.uint8)
                res['rc_map'] = np.array(
                    [self.lib.sharp_pdiff_map(d, i, _p(maps[i]), info.map_w) for i in range(nf)], np.int32
                )
                res['map'] = maps
            if residual:
                rr, hashes, sums, maxs = [], [], [], []
                for i in range(nf):
                    r = np.zeros((h, w), np.float32)
                    rr.append(self.lib.sharp_pdiff_residual(d, i, _p(r), w))
                    hashes.append(np.frombuffer(hashlib.sha256(r.tobytes()).digest(), np.uint8))
                    sums.append(r.astype(np.float64).sum())
                    maxs.append(r.max())
                res.update(
                    rc_residual=np.array(rr, np.int32), residual_sha256=np.stack(hashes),
                    residual_sum=np.array(sums, np.float64), residual_max=np.array(maxs, np.float32),
                )  # fmt: skip
        finally:
            self.lib.sharp_pdiff_close(d)
        return res

    # ---- crawl, defocus
    def crawl_at(self, rgb, prior, box, grow, dilate, max_side, mw, mh, cue=None):
        """prior None or a (ph, pw) mask; cue None calls sharp_crawl_at, else sharp_crawl_at_dfx"""
        a = _contig(rgb, np.uint8)
        h, w = a.shape[:2]
        pr = None if prior is None else _contig(prior, np.uint8)
        r = CrawlRes()
        mask = np.zeros((mh, mw), np.uint8)
        b = _fbox(box)
        pw, ph = (0, 0) if pr is None else (pr.shape[1], pr.shape[0])
        if cue is None:
            rc = self.lib.sharp_crawl_at(
                _p(a), w, h, 3 * w, _p(pr), pw, ph, C.addressof(b), grow, dilate, max_side, _sref(r), _p(mask), mw, mh
            )
        else:
            c, keep = self._cue(cue)
            rc = self.lib.sharp_crawl_at_dfx(
                _p(a), w, h, 3 * w, _p(pr), pw, ph, C.addressof(b), grow, dilate, max_side, _sref(c), _sref(r), _p(mask), mw, mh
            )  # fmt: skip
            del keep
        return dict(rc=np.int32(rc), mask=mask, **sdict(r))

    def defocus_params_default(self):
        p = DefocusParams()
        self.lib.sharp_defocus_params_default(_sref(p))
        return sdict(p)

    def defocus_cue_default(self):
        c = DefocusCue()
        self.lib.sharp_defocus_cue_default(_sref(c))
        return sdict(c)

    def defocus_map_u8(self, gray, params=None):
        """params None (NULL: the defaults) or a dict of DefocusParams fields over the defaults"""
        g = _contig(gray, np.uint8)
        par = None
        if params is not None:
            par = DefocusParams()
            self.lib.sharp_defocus_params_default(_sref(par))
            sfill(par, params)
        step = par.step if par is not None else self.defocus_params_default()['step'].item()
        gw, gh = g.shape[1] // step, g.shape[0] // step
        sigma, conf, sparse = (np.zeros((gh, gw), np.float32) for _ in range(3))
        info = DefocusInfo()
        rc = self.lib.sharp_defocus_map_u8(
            _p(g), g.shape[1], g.shape[0], g.shape[1], None if par is None else _sref(par),
            _p(sigma), _p(conf), _p(sparse), _sref(info),
        )  # fmt: skip
        return dict(rc=np.int32(rc), sigma=sigma, conf=conf, sparse=sparse, **sdict(info))


# ---------------------------------------------------------------------------------------------- ABI 4 adapter
class ICImage(C.Structure):
    """imgcore's ic_image: a view of caller memory (strides in elements, negative for bottom-up rows)"""

    _fields_ = [
        ('data', C.c_void_p), ('width', C.c_int32), ('height', C.c_int32), ('stride', C.c_ssize_t),
        ('pixel', C.c_int32), ('layout', C.c_int32),
    ]  # fmt: skip


class ICBlob(C.Structure):
    _fields_ = [('data', C.c_void_p), ('size', C.c_size_t), ('offset', C.c_int64)]


class ICBox(C.Structure):
    """imgcore's ic_box: half-open (x0, y0, x1, y1)"""

    _fields_ = [('x0', C.c_int32), ('y0', C.c_int32), ('x1', C.c_int32), ('y1', C.c_int32)]


IC_U8, IC_U16, IC_F32 = 1, 2, 3
IC_GREY, IC_RGB8, IC_CFA_RGGB = 1, 2, 3
_PIXEL = {np.dtype(np.uint8): IC_U8, np.dtype(np.uint16): IC_U16, np.dtype(np.float32): IC_F32}
# ic_status -> the ABI 3 return code the references hold (IC_E_DECODE is the ABI 3 JPEG error; the HEVC code -7 has no
# separate ABI 4 value, so no case may depend on it)
_LEGACY = {0: 0, -1: -1, -2: -2, -3: -3, -4: -5, -5: -6, -6: -4, -7: -8}
# the domains converted so far, as the bits of the temporary export sharp_abi4_wip()
DOMAINS = ('measure', 'jpeg', 'cr3', 'debug', 'subject', 'mask', 'rawfeat', 'denoise', 'track', 'motion', 'klt',
           'pdiff', 'crawl', 'defocus')  # fmt: skip
# ABI 4 signatures per domain (the codes of SIGS); a name in both tables has the ABI 4 form once its domain is
# converted
SIGS4 = {
    'measure': {
        'sharp_last_error': ('c', ''),
        'sharp_profile_ms': ('i', 'p i'),
        'sharp_isa_available': ('i', 'i p'),
        'sharp_get_isa': ('i', 'p'),
        'sharp_set_isa': ('i', 'i p'),
        'sharp_model_default': ('i', 'p'),
        'sharp_model_legacy': ('i', 'p'),
        'sharp_model_get': ('i', 'p'),
        'sharp_model_set': ('i', 'p'),
        'sharp_classify': ('i', 'p f'),
        'sharp_level_name': ('c', 'i'),
        'sharp_measure': ('i', 'p p f p'),
    },
    'cr3': {
        'sharp_measure_cr3': ('i', 'c p f p'),
        'sharp_cr3_jpeg': ('i', 'c p'),
        'sharp_free_blob': ('v', 'p'),
        'sharp_measure_cr3_batch': ('i', 'i p p p i p p p'),
    },
    'debug': {
        'sharp_measure_debug': ('i', 'p p f p p'),
        'sharp_free_debug': ('v', 'p'),
    },
    'subject': {
        'sharp_subject_rgb': ('i', 'p p p p'),
        'sharp_subject_rgb_seeded': ('i', 'p p p p p'),
        'sharp_subject_rgb_hybrid': ('i', 'p p p p p p p'),
    },
    'mask': {
        'sharp_measure_mask': ('i', 'p p f p'),
        'sharp_mask_debug': ('i', 'p p f p p'),
        'sharp_mask_ex': ('i', 'p p p f i p p p i p'),
    },
    'rawfeat': {
        'sharp_raw_noise_table': ('i', 'i p p p'),
        'sharp_raw_noise_a': ('i', 'd p p'),
        'sharp_raw_ob_variance': ('i', 'p i p'),
        'sharp_raw_lum_features': ('i', 'p i p p d p i p'),
    },
    'denoise': {
        'sharp_dn_params_default': ('i', 'p'),
        'sharp_raw_denoise_grey': ('i', 'p i p p p d p p i p p'),
    },
    'motion': {
        'sharp_mh_params_default': ('i', 'p'),
        'sharp_motion_mh': ('i', 'p p p p p p p p'),
    },
    'crawl': {
        'sharp_crawl_at': ('i', 'p p p f f i p p'),
    },
    'defocus': {
        'sharp_crawl_at_dfx': ('i', 'p p p f f i p p p'),
        'sharp_defocus_params_default': ('i', 'p'),
        'sharp_defocus_map': ('i', 'p p p p p p'),
        'sharp_defocus_cue_default': ('i', 'p'),
        'sharp_subject_dfx_rgb': ('i', 'p p p p p p p'),
    },
    'pdiff': {
        'sharp_pdiff_params_default': ('i', 'p'),
        'sharp_pdiff_open': ('i', 'i i p p'),
        'sharp_pdiff_threads': ('i', 'p i'),
        'sharp_pdiff_push': ('i', 'p p p p'),
        'sharp_pdiff_seed': ('i', 'p i p'),
        'sharp_pdiff_seed_auto': ('i', 'p p'),
        'sharp_pdiff_finish': ('i', 'p p'),
        'sharp_pdiff_get': ('i', 'p p p p'),
        'sharp_pdiff_map': ('i', 'p i p'),
        'sharp_pdiff_residual': ('i', 'p i p'),
    },
    'klt': {
        'sharp_klt_params_default': ('i', 'p'),
        'sharp_klt_open': ('i', 'i i p p'),
        'sharp_klt_push': ('i', 'p p'),
        'sharp_klt_finish': ('i', 'p p'),
        'sharp_klt_get': ('i', 'p p p p p p p'),
    },
    'track': {
        'sharp_track_match': ('i', 'p p p f f f f p i p'),
        'sharp_track_peaks': ('i', 'p p p f f f f p i i p p'),
    },
    'jpeg': {
        'sharp_measure_jpeg': ('i', 'p z p f p'),
        'sharp_jpeg_size': ('i', 'p z p p'),
        'sharp_jpeg_luma': ('i', 'p z p p'),
    },
}
# the per-module version functions ABI 4 removed: their last values, which the `versions` case still records
_OLD_VERSIONS = {'sharp_': 3, 'debug_': 3, 'motion_': 1, 'klt_': 1, 'pdiff_': 2, 'defocus_': 2, 'denoise_': 1,
                 'rawfeat_': 1}  # fmt: skip


def _img(a, layout=IC_GREY):
    """ic_image view of a numpy array: 2-D grey (u8, u16 or f32) or 3-D RGB (u8, strides in elements)"""
    a = np.asarray(a)
    h, w = a.shape[:2]
    return ICImage(a.ctypes.data, w, h, a.strides[0] // a.itemsize, _PIXEL[a.dtype], layout)


def _ibox(b):
    return ICBox(*[int(v) for v in b])


class Abi4(Abi3):
    """ABI 4 adapter, also for a mixed library (the ABI 4 conversion is one domain per commit): per domain it calls
    the ABI 4 export when the library has converted that domain, else the ABI 3 one; the methods keep the ABI 3
    adapter's signatures and return the ABI 3 return codes and dictionary keys, so one set of references serves both"""

    def __init__(self, lib):
        super().__init__(lib)
        self._wip = (1 << len(DOMAINS)) - 1 if hasattr(lib, 'sharp_abi_version') else 0
        for domain, sigs in SIGS4.items():
            if self.converted(domain):
                for name, (res, args) in sigs.items():
                    fn = getattr(lib, name)
                    fn.restype = None if res == 'v' else _CODE[res]
                    fn.argtypes = [_CODE[c] for c in args.split()]

    def converted(self, domain):
        """True when the library has the ABI 4 form of this domain's exports"""
        return bool(self._wip >> DOMAINS.index(domain) & 1)

    @staticmethod
    def legacy(rc):
        """ABI 4 ic_status -> the ABI 3 return code"""
        return _LEGACY.get(int(rc), int(rc))

    # ---- measure domain: isa, model, levels, box measurement
    def set_isa(self, isa):
        if not self.converted('measure'):
            return super().set_isa(isa)
        ok, act = C.c_int32(), C.c_int32()
        self.lib.sharp_isa_available(isa, C.byref(ok))
        if not ok.value:
            return False
        rc = self.lib.sharp_set_isa(isa, C.byref(act))
        if rc or act.value != isa:
            sys.exit(f'sharp_set_isa({isa}) returned {rc}, active {act.value}')
        return True

    def versions(self):
        L = self.lib
        out = {}
        for n, v in _OLD_VERSIONS.items():
            fn = getattr(L, f'sharp_{n}version', None)
            out[n + 'version'] = np.int32(fn() if fn else v)
        if self.converted('measure'):
            isa = C.c_int32()
            L.sharp_get_isa(C.byref(isa))
            out['get_isa'] = np.int32(isa.value)
        else:
            out['get_isa'] = np.int32(L.sharp_get_isa())
        for i in range(4):
            out[f'isa_name_{i}'] = L.sharp_isa_name(i) or b'<null>'
        return out

    def model(self, which):
        if not self.converted('measure'):
            return super().model(which)
        m = Model()
        getattr(self.lib, f'sharp_model_{which}')(_sref(m))
        return sdict(m)

    def model_set(self, d):
        if not self.converted('measure'):
            return super().model_set(d)
        m = sfill(Model(), d)
        self.lib.sharp_model_set(_sref(m))

    def classify(self, feat, iso):
        if not self.converted('measure'):
            return super().classify(feat, iso)
        f = sfill(Features(), feat)
        self.lib.sharp_classify(_sref(f), iso)
        return sdict(f)

    def band_name(self, band):
        if not self.converted('measure'):
            return super().band_name(band)
        return self.lib.sharp_level_name(band) or b'<null>'

    def _measure4(self, img, box, iso):
        f = Features()
        im, b = _img(img), _ibox(box)
        rc = self.lib.sharp_measure(C.addressof(im), C.addressof(b), iso, _sref(f))
        return dict(rc=np.int32(self.legacy(rc)), **sdict(f))

    def measure_u8(self, img, box, iso):
        if not self.converted('measure'):
            return super().measure_u8(img, box, iso)
        return self._measure4(img, box, iso)

    def measure_f32(self, img, box, iso):
        if not self.converted('measure'):
            return super().measure_f32(img, box, iso)
        return self._measure4(img, box, iso)

    # ---- debug domain
    def _dfree(self, d):
        if not self.converted('debug'):
            return super()._dfree(d)
        self.lib.sharp_free_debug(_sref(d))

    def _debug4(self, img, box, iso):
        f, d = Features(), Debug()
        im, b = _img(img), _ibox(box)
        rc = self.lib.sharp_measure_debug(C.addressof(im), C.addressof(b), iso, _sref(f), _sref(d))
        out = dict(rc=np.int32(self.legacy(rc)), **sdict(f))
        out.update({'dbg.' + k: v for k, v in self._debug_dict(d).items()})
        self._dfree(d)
        return out

    def measure_debug_u8(self, img, box, iso):
        if not self.converted('debug'):
            return super().measure_debug_u8(img, box, iso)
        return self._debug4(img, box, iso)

    def measure_debug_f32(self, img, box, iso):
        if not self.converted('debug'):
            return super().measure_debug_f32(img, box, iso)
        return self._debug4(img, box, iso)

    # ---- JPEG
    def measure_jpeg(self, jpeg, box, iso):
        if not self.converted('jpeg'):
            return super().measure_jpeg(jpeg, box, iso)
        buf = np.frombuffer(jpeg, np.uint8)
        f = Features()
        b = _ibox(box)
        rc = self.lib.sharp_measure_jpeg(_p(buf), buf.size, C.addressof(b), iso, _sref(f))
        return dict(rc=np.int32(self.legacy(rc)), **sdict(f))

    def jpeg_size(self, jpeg):
        if not self.converted('jpeg'):
            return super().jpeg_size(jpeg)
        buf = np.frombuffer(jpeg, np.uint8)
        w, h = C.c_int32(), C.c_int32()
        rc = self.lib.sharp_jpeg_size(_p(buf), buf.size, C.addressof(w), C.addressof(h))
        return {'rc': np.int32(self.legacy(rc)), 'width': np.int32(w.value), 'height': np.int32(h.value)}

    def jpeg_luma(self, jpeg, region, pad=0):
        if not self.converted('jpeg'):
            return super().jpeg_luma(jpeg, region, pad)
        x0, y0, x1, y1 = region
        buf = np.frombuffer(jpeg, np.uint8)
        w, h = max(x1 - x0, 1), max(y1 - y0, 1)
        out = np.zeros((h, w + pad), np.uint8)
        im = ICImage(out.ctypes.data, w, h, w + pad, IC_U8, IC_GREY)  # the row stride includes the padding
        b = _ibox(region)
        rc = self.lib.sharp_jpeg_luma(_p(buf), buf.size, C.addressof(b), C.addressof(im))
        return {'rc': np.int32(self.legacy(rc)), 'luma': out}

    # ---- CR3
    def measure_cr3(self, path, box, iso):
        if not self.converted('cr3'):
            return super().measure_cr3(path, box, iso)
        f = Features()
        b = _ibox(box)
        rc = self.lib.sharp_measure_cr3(os.fsencode(path), C.addressof(b), iso, _sref(f))
        return dict(rc=np.int32(self.legacy(rc)), **sdict(f))

    def _blob(self, path):
        """-> (rc, offset, size, bytes or None) of sharp_cr3_jpeg, the blob freed"""
        blob = C.c_void_p()
        rc = self.lib.sharp_cr3_jpeg(os.fsencode(path), C.addressof(blob))
        if rc != 0 or not blob.value:
            return self.legacy(rc), 0, 0, None
        hdr = ICBlob.from_address(blob.value)
        data = C.string_at(hdr.data, hdr.size)
        off, size = hdr.offset, hdr.size
        self.lib.sharp_free_blob(blob.value)
        return 0, off, size, data

    def cr3_jpeg_bytes(self, path):
        if not self.converted('cr3'):
            return super().cr3_jpeg_bytes(path)
        return self._blob(path)[3]

    def cr3_jpeg(self, path):
        """the ABI 4 export has no offset-and-size-only call: the `_nobuf` fields repeat the blob's offset and size"""
        if not self.converted('cr3'):
            return super().cr3_jpeg(path)
        rc, off, size, data = self._blob(path)
        out = {'rc': np.int32(rc), 'offset': np.uint64(off), 'size': np.uint64(size)}
        if data is not None:
            out['sha256'] = np.frombuffer(hashlib.sha256(data).digest(), np.uint8)
        out['rc_nobuf'] = np.int32(rc)
        out['offset_nobuf'], out['size_nobuf'] = np.uint64(off), np.uint64(size)
        return out

    def measure_cr3_batch(self, paths, boxes, isos, threads):
        if not self.converted('cr3'):
            return super().measure_cr3_batch(paths, boxes, isos, threads)
        n = len(paths)
        arr = (C.c_char_p * n)(*[os.fsencode(p) for p in paths])
        bx = _contig(boxes, np.int32).reshape(n, 4)
        iso = _contig(isos, np.float32)
        out = (Features * n)()
        rc = np.zeros(n, np.int32)
        ok = C.c_int32()
        r = self.lib.sharp_measure_cr3_batch(
            n, C.addressof(arr), _p(bx), _p(iso), threads, C.addressof(out), _p(rc), C.addressof(ok)
        )
        assert r == 0
        rc = np.array([self.legacy(int(x)) for x in rc], np.int32)
        res = {'ok': np.int32(ok.value), 'rc': rc}
        rows = [sdict(out[i]) for i in range(n)]
        res.update({k: np.stack([r[k] for r in rows]) for k in rows[0]})
        return res

    # ---- subject finders
    @staticmethod
    def _rgb_img(a, w, h, stride):
        return ICImage(a.ctypes.data, w, h, stride, IC_U8, IC_RGB8)

    def subject_rgb(self, rgb, box, stride_pad=0):
        if not self.converted('subject'):
            return super().subject_rgb(rgb, box, stride_pad)
        a = _contig(rgb, np.uint8)
        h, w = a.shape[:2]
        s = Subject()
        mask = np.zeros((h, w), np.uint8)
        b = _ibox(box)
        stride = 3 * w + stride_pad
        if stride_pad:  # a padded copy, to exercise the row stride
            buf = np.zeros((h, stride), np.uint8)
            buf[:, : 3 * w] = a.reshape(h, 3 * w)
            a = buf
        im = self._rgb_img(a, w, h, stride)
        rc = self.lib.sharp_subject_rgb(C.addressof(im), C.addressof(b), _sref(s), _p(mask))
        return dict(rc=np.int32(self.legacy(rc)), mask=mask, **sdict(s))

    def subject_rgb_neg_stride(self, rgb, box):
        if not self.converted('subject'):
            return super().subject_rgb_neg_stride(rgb, box)
        a = _contig(rgb, np.uint8)
        h, w = a.shape[:2]
        s = Subject()
        b = _ibox(box)
        im = ICImage(a.ctypes.data + (h - 1) * 3 * w, w, h, -3 * w, IC_U8, IC_RGB8)
        return {
            'rc': np.int32(self.legacy(self.lib.sharp_subject_rgb(C.addressof(im), C.addressof(b), _sref(s), None)))
        }

    def subject_rgb_seeded(self, rgb, box, seed):
        if not self.converted('subject'):
            return super().subject_rgb_seeded(rgb, box, seed)
        a = _contig(rgb, np.uint8)
        h, w = a.shape[:2]
        s = Subject()
        mask = np.zeros((h, w), np.uint8)
        sd = None if seed is None else _contig(seed, np.uint8)
        im, b = self._rgb_img(a, w, h, 3 * w), _ibox(box)
        rc = self.lib.sharp_subject_rgb_seeded(C.addressof(im), C.addressof(b), _p(sd), _sref(s), _p(mask))
        return dict(rc=np.int32(self.legacy(rc)), mask=mask, **sdict(s))

    def subject_rgb_hybrid(self, rgb, box, seed, cam):
        if not self.converted('subject'):
            return super().subject_rgb_hybrid(rgb, box, seed, cam)
        a = _contig(rgb, np.uint8)
        h, w = a.shape[:2]
        s = Subject()
        mask = np.zeros((h, w), np.uint8)
        sd = None if seed is None else _contig(seed, np.uint8)
        cm = None if cam is None else _contig(cam, np.uint8)
        how = C.c_int32(-7)
        im, b = self._rgb_img(a, w, h, 3 * w), _ibox(box)
        rc = self.lib.sharp_subject_rgb_hybrid(
            C.addressof(im), C.addressof(b), _p(sd), _p(cm), _sref(s), _p(mask), C.addressof(how)
        )
        return dict(rc=np.int32(self.legacy(rc)), how=np.int32(how.value), mask=mask, **sdict(s))

    # ---- mask-aware features
    def measure_mask_u8(self, gray, mask, iso):
        if not self.converted('mask'):
            return super().measure_mask_u8(gray, mask, iso)
        g, m = _contig(gray, np.uint8), _contig(mask, np.uint8)
        o = SubjectFeatures()
        im = _img(g)
        rc = self.lib.sharp_measure_mask(C.addressof(im), _p(m), iso, _sref(o))
        return dict(rc=np.int32(self.legacy(rc)), **sdict(o))

    def measure_mask_debug_u8(self, gray, mask, iso):
        if not self.converted('mask'):
            return super().measure_mask_debug_u8(gray, mask, iso)
        g, m = _contig(gray, np.uint8), _contig(mask, np.uint8)
        o, d = SubjectFeatures(), Debug()
        im = _img(g)
        rc = self.lib.sharp_mask_debug(C.addressof(im), _p(m), iso, _sref(o), _sref(d))
        out = dict(rc=np.int32(self.legacy(rc)), **sdict(o))
        out.update({'dbg.' + k: v for k, v in self._debug_dict(d).items()})
        self._dfree(d)
        return out

    def measure_mask_ex_u8(self, gray, mask, exclude, iso, flags, tiles_cap=4096, with_debug=False):
        if not self.converted('mask'):
            return super().measure_mask_ex_u8(gray, mask, exclude, iso, flags, tiles_cap, with_debug)
        g, m = _contig(gray, np.uint8), _contig(mask, np.uint8)
        ex = None if exclude is None else _contig(exclude, np.uint8)
        o, e, d = SubjectFeatures(), SubjectFeaturesEx(), Debug()
        tiles = (MaskTile * tiles_cap)() if tiles_cap else None
        im = _img(g)
        rc = self.lib.sharp_mask_ex(
            C.addressof(im),
            _p(m),
            _p(ex),
            iso,
            flags,
            _sref(o),
            _sref(e),
            None if tiles is None else C.addressof(tiles),
            tiles_cap,
            _sref(d) if with_debug else None,
        )
        out = dict(rc=np.int32(self.legacy(rc)), **sdict(o))
        out.update({'ex.' + k: v for k, v in sdict(e).items()})
        n = min(e.n_tiles, tiles_cap)
        out.update(struct_columns(MaskTile, C.addressof(tiles) if tiles is not None else 0, n, 'tile.'))
        if with_debug:
            out.update({'dbg.' + k: v for k, v in self._debug_dict(d).items()})
            self._dfree(d)
        return out

    # ---- RAW features
    def raw_noise_table(self):
        if not self.converted('rawfeat'):
            return super().raw_noise_table()
        n, n2 = C.c_int32(0), C.c_int32(0)
        self.lib.sharp_raw_noise_table(0, None, None, C.byref(n))
        iso, a = np.zeros(n.value, np.float64), np.zeros(n.value, np.float64)
        self.lib.sharp_raw_noise_table(n.value, _p(iso), _p(a), C.byref(n2))
        return {'n': np.int32(n.value), 'n2': np.int32(n2.value), 'iso': iso, 'a': a}

    def raw_noise_a(self, iso, table=None):
        if not self.converted('rawfeat'):
            return super().raw_noise_a(iso, table)
        v = C.c_double(0)
        if table is None:
            self.lib.sharp_raw_noise_a(iso, None, C.byref(v))
            return np.float64(v.value)
        ti, ta = _contig(table[0], np.float64), _contig(table[1], np.float64)
        t = RawNoise(n=len(ti), iso=ti.ctypes.data, a=ta.ctypes.data)
        self.lib.sharp_raw_noise_a(iso, _sref(t), C.byref(v))
        return np.float64(v.value)

    def raw_ob_variance(self, ob, cfa):
        if not self.converted('rawfeat'):
            return super().raw_ob_variance(ob, cfa)
        a = _contig(ob, np.uint16)
        var = np.zeros(4, np.float64)
        im = _img(a, IC_CFA_RGGB)
        rc = self.lib.sharp_raw_ob_variance(C.addressof(im), cfa, _p(var))
        return {'rc': np.int32(self.legacy(rc)), 'var': var}

    def raw_lum_features(self, win, cfa, black, ob_var, iso, table=None, threads=1):
        if not self.converted('rawfeat'):
            return super().raw_lum_features(win, cfa, black, ob_var, iso, table, threads)
        a = _contig(win, np.uint16)
        bl, ov = _contig(black, np.float64), _contig(ob_var, np.float64)
        nz, keep = self._noise(table)
        o = RawFeat()
        im = _img(a, IC_CFA_RGGB)
        rc = self.lib.sharp_raw_lum_features(
            C.addressof(im), cfa, _p(bl), _p(ov), iso, None if nz is None else _sref(nz), threads, _sref(o)
        )
        del keep
        return dict(rc=np.int32(self.legacy(rc)), **sdict(o))

    # ---- RAW denoiser
    def dn_params_default(self):
        if not self.converted('denoise'):
            return super().dn_params_default()
        p = DnParams()
        self.lib.sharp_dn_params_default(_sref(p))
        return sdict(p)

    def raw_denoise_grey(self, win, cfa, black, gain, ob_var, iso, table=None, params=None, threads=1):
        if not self.converted('denoise'):
            return super().raw_denoise_grey(win, cfa, black, gain, ob_var, iso, table, params, threads)
        a = _contig(win, np.uint16)
        bl, gn, ov = _contig(black, np.float64), _contig(gain, np.float64), _contig(ob_var, np.float64)
        nz, keep = self._noise(table)
        par = None
        if params is not None:
            par = DnParams()
            self.lib.sharp_dn_params_default(_sref(par))
            sfill(par, params)
        h, w = a.shape[0] & ~1, a.shape[1] & ~1
        out = np.zeros((h, w), np.float32)
        info = DnInfo()
        wi, oi = _img(a, IC_CFA_RGGB), _img(out)
        rc = self.lib.sharp_raw_denoise_grey(
            C.addressof(wi), cfa, _p(bl), _p(gn), _p(ov), iso,
            None if nz is None else _sref(nz), None if par is None else _sref(par), threads,
            C.addressof(oi), _sref(info),
        )  # fmt: skip
        del keep
        return dict(rc=np.int32(self.legacy(rc)), out=out, **{'info.' + k: v for k, v in sdict(info).items()})

    # ---- tracking
    def track_match(self, img, tmpl, weight, cx, cy, rx, ry, scales):
        if not self.converted('track'):
            return super().track_match(img, tmpl, weight, cx, cy, rx, ry, scales)
        im, t = _contig(img, np.uint8), _contig(tmpl, np.uint8)
        wt = None if weight is None else _contig(weight, np.uint8)
        sc = _contig(scales, np.float32)
        out = np.zeros(8, np.float32)
        ii, ti = _img(im), _img(t)
        wi = None if wt is None else _img(wt)
        rc = self.lib.sharp_track_match(
            C.addressof(ii), C.addressof(ti), None if wi is None else C.addressof(wi),
            cx, cy, rx, ry, _p(sc), len(sc), _p(out),
        )  # fmt: skip
        return {'rc': np.int32(self.legacy(rc)), 'out8': out}

    def track_peaks(self, img, tmpl, weight, cx, cy, rx, ry, scales, k):
        if not self.converted('track'):
            return super().track_peaks(img, tmpl, weight, cx, cy, rx, ry, scales, k)
        im, t = _contig(img, np.uint8), _contig(tmpl, np.uint8)
        wt = None if weight is None else _contig(weight, np.uint8)
        sc = _contig(scales, np.float32)
        peaks = np.zeros(k * 4, np.float32)
        ii, ti = _img(im), _img(t)
        wi = None if wt is None else _img(wt)
        n = C.c_int32(0)
        rc = self.lib.sharp_track_peaks(
            C.addressof(ii), C.addressof(ti), None if wi is None else C.addressof(wi),
            cx, cy, rx, ry, _p(sc), len(sc), k, _p(peaks), C.byref(n),
        )  # fmt: skip
        return {'rc': np.int32(n.value if rc == 0 else self.legacy(rc)), 'peaks': peaks.reshape(k, 4)}

    # ---- block vectors
    def mh_params_default(self):
        if not self.converted('motion'):
            return super().mh_params_default()
        p = MhParams()
        self.lib.sharp_mh_params_default(_sref(p))
        return sdict(p)

    def motion_mh(self, a, b, params=None):
        if not self.converted('motion'):
            return super().motion_mh(a, b, params)
        A, B = _contig(a, np.uint8), _contig(b, np.uint8)
        par = None
        if params is not None:
            par = MhParams()
            self.lib.sharp_mh_params_default(_sref(par))
            sfill(par, params)
        pp = None if par is None else _sref(par)
        ia, ib = _img(A), _img(B)
        info = MhInfo()
        rc0 = self.lib.sharp_motion_mh(C.addressof(ia), C.addressof(ib), pp, None, None, None, None, _sref(info))
        res = dict(rc_grid=np.int32(self.legacy(rc0)), **{'grid.' + k: v for k, v in sdict(info).items()})
        n = max(info.nx * info.ny, 0)
        vx, vy, ncc = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
        hyp = np.zeros(n, np.int8)
        info2 = MhInfo()
        rc = self.lib.sharp_motion_mh(
            C.addressof(ia), C.addressof(ib), pp, _p(vx), _p(vy), _p(ncc), _p(hyp), _sref(info2)
        )  # fmt: skip
        res.update(rc=np.int32(self.legacy(rc)), vx=vx, vy=vy, ncc=ncc, hyp=hyp, **sdict(info2))
        return res

    def klt_params_default(self):
        if not self.converted('klt'):
            return super().klt_params_default()
        p = KltParams()
        self.lib.sharp_klt_params_default(_sref(p))
        return sdict(p)

    def klt_run(self, frames, params=None):
        if not self.converted('klt'):
            return super().klt_run(frames, params)
        h, w = frames[0].shape
        par = None
        if params is not None:
            par = KltParams()
            self.lib.sharp_klt_params_default(_sref(par))
            sfill(par, params)
        k = C.c_void_p()
        res = {}
        rc = self.lib.sharp_klt_open(w, h, None if par is None else _sref(par), C.addressof(k))
        res['rc_open'] = np.int32(self.legacy(rc))
        if rc != 0:
            return res
        try:
            pushes = []
            for f in frames:
                fa = _contig(f, np.uint8)
                fi = _img(fa)
                pushes.append(self.legacy(self.lib.sharp_klt_push(k, C.addressof(fi))))
            res['rc_push'] = np.array(pushes, np.int32)
            info = KltInfo()
            res['rc_finish'] = np.int32(self.legacy(self.lib.sharp_klt_finish(k, _sref(info))))
            res.update({'info.' + n: v for n, v in sdict(info).items()})
            nt, nf = info.tracks, info.frames
            x, y, r = (np.zeros(nt * nf, np.float32) for _ in range(3))
            blob = np.zeros(nt * nf, np.int32)
            steps, blobs = (KltStep * max(nf - 1, 1))(), (KltBlob * max(info.blobs, 1))()
            rg = self.lib.sharp_klt_get(k, _p(x), _p(y), _p(r), _p(blob), C.addressof(steps), C.addressof(blobs))
            res['rc_get'] = np.int32(self.legacy(rg))
            res.update(x=x.reshape(nt, nf), y=y.reshape(nt, nf), res=r.reshape(nt, nf), blob=blob.reshape(nt, nf))
            res.update(struct_columns(KltStep, C.addressof(steps), nf - 1, 'step.'))
            res.update(struct_columns(KltBlob, C.addressof(blobs), info.blobs, 'blob.'))
        finally:
            self.lib.sharp_klt_close(k)
        return res

    def pdiff_params_default(self):
        if not self.converted('pdiff'):
            return super().pdiff_params_default()
        p = PdiffParams()
        self.lib.sharp_pdiff_params_default(_sref(p))
        return sdict(p)

    def pdiff_run(self, frames, params=None, threads=None, seeds=(), auto_seed=False, chroma=None, residual=False):
        if not self.converted('pdiff'):
            return super().pdiff_run(frames, params, threads, seeds, auto_seed, chroma, residual)
        h, w = frames[0].shape
        par = None
        if params is not None:
            par = PdiffParams()
            self.lib.sharp_pdiff_params_default(_sref(par))
            sfill(par, params)
        d = C.c_void_p()
        res = {}
        rc = self.lib.sharp_pdiff_open(w, h, None if par is None else _sref(par), C.addressof(d))
        res['rc_open'] = np.int32(self.legacy(rc))
        if rc != 0:
            return res
        L = self.legacy
        try:
            if threads is not None:
                res['rc_threads'] = np.int32(L(self.lib.sharp_pdiff_threads(d, threads)))
            rcs = []
            for i, f in enumerate(frames):
                g = _contig(f, np.uint8)
                gi = _img(g)
                if chroma is None:
                    rcs.append(L(self.lib.sharp_pdiff_push(d, C.addressof(gi), None, None)))
                else:
                    cb, cr = _contig(chroma[i][0], np.uint8), _contig(chroma[i][1], np.uint8)
                    bi, ri = _img(cb), _img(cr)
                    rcs.append(L(self.lib.sharp_pdiff_push(d, C.addressof(gi), C.addressof(bi), C.addressof(ri))))
            res['rc_push'] = np.array(rcs, np.int32)
            if auto_seed:
                bx = np.zeros(4, np.float32)
                res['rc_seed_auto'] = np.int32(L(self.lib.sharp_pdiff_seed_auto(d, _p(bx))))
                res['seed_auto_box'] = bx
            res['rc_seed'] = np.array(
                [L(self.lib.sharp_pdiff_seed(d, fr, C.addressof(_fbox(b)))) for fr, b in seeds], np.int32
            )
            info = PdiffInfo()
            res['rc_finish'] = np.int32(L(self.lib.sharp_pdiff_finish(d, _sref(info))))
            res.update({'info.' + n: v for n, v in sdict(info).items()})
            nf, nb, nt = info.frames, info.blobs, info.targets
            fr, bl, tg = (PdiffFrame * max(nf, 1))(), (PdiffBlob * max(nb, 1))(), (PdiffTarget * max(nt * nf, 1))()
            res['rc_get'] = np.int32(L(self.lib.sharp_pdiff_get(d, C.addressof(fr), C.addressof(bl), C.addressof(tg))))
            res.update(struct_columns(PdiffFrame, C.addressof(fr), nf, 'frame.'))
            res.update(struct_columns(PdiffBlob, C.addressof(bl), nb, 'blob.'))
            res.update(struct_columns(PdiffTarget, C.addressof(tg), nt * nf, 'target.'))
            if info.map_w:
                maps = np.zeros((nf, info.map_h, info.map_w), np.uint8)
                mrc = []
                for i in range(nf):
                    mi = _img(maps[i])
                    mrc.append(L(self.lib.sharp_pdiff_map(d, i, C.addressof(mi))))
                res['rc_map'] = np.array(mrc, np.int32)
                res['map'] = maps
            if residual:
                rr, hashes, sums, maxs = [], [], [], []
                for i in range(nf):
                    r = np.zeros((h, w), np.float32)
                    ri = _img(r)
                    rr.append(L(self.lib.sharp_pdiff_residual(d, i, C.addressof(ri))))
                    hashes.append(np.frombuffer(hashlib.sha256(r.tobytes()).digest(), np.uint8))
                    sums.append(r.astype(np.float64).sum())
                    maxs.append(r.max())
                res.update(
                    rc_residual=np.array(rr, np.int32), residual_sha256=np.stack(hashes),
                    residual_sum=np.array(sums, np.float64), residual_max=np.array(maxs, np.float32),
                )  # fmt: skip
        finally:
            self.lib.sharp_pdiff_close(d)
        return res

    def crawl_at(self, rgb, prior, box, grow, dilate, max_side, mw, mh, cue=None):
        if not self.converted('crawl' if cue is None else 'defocus'):
            return super().crawl_at(rgb, prior, box, grow, dilate, max_side, mw, mh, cue)
        a = _contig(rgb, np.uint8)
        ai = _img(a, IC_RGB8)
        pr = None if prior is None else _contig(prior, np.uint8)
        pi = None if pr is None else _img(pr)
        r = CrawlRes()
        mask = np.zeros((mh, mw), np.uint8)
        mi = _img(mask)
        b = _fbox(box)
        pa = None if pi is None else C.addressof(pi)
        if cue is None:
            rc = self.lib.sharp_crawl_at(
                C.addressof(ai), pa, C.addressof(b), grow, dilate, max_side, _sref(r), C.addressof(mi)
            )  # fmt: skip
        else:
            c, keep = self._cue(cue)
            rc = self.lib.sharp_crawl_at_dfx(
                C.addressof(ai), pa, C.addressof(b), grow, dilate, max_side, _sref(c), _sref(r), C.addressof(mi)
            )  # fmt: skip
            del keep
        return dict(rc=np.int32(self.legacy(rc)), mask=mask, **sdict(r))

    # ---- defocus
    def defocus_params_default(self):
        if not self.converted('defocus'):
            return super().defocus_params_default()
        p = DefocusParams()
        self.lib.sharp_defocus_params_default(_sref(p))
        return sdict(p)

    def defocus_cue_default(self):
        if not self.converted('defocus'):
            return super().defocus_cue_default()
        c = DefocusCue()
        self.lib.sharp_defocus_cue_default(_sref(c))
        return sdict(c)

    def defocus_map_u8(self, gray, params=None):
        if not self.converted('defocus'):
            return super().defocus_map_u8(gray, params)
        g = _contig(gray, np.uint8)
        par = None
        if params is not None:
            par = DefocusParams()
            self.lib.sharp_defocus_params_default(_sref(par))
            sfill(par, params)
        step = par.step if par is not None else self.defocus_params_default()['step'].item()
        gw, gh = g.shape[1] // step, g.shape[0] // step
        sigma, conf, sparse = (np.zeros((gh, gw), np.float32) for _ in range(3))
        info = DefocusInfo()
        gi = _img(g)
        rc = self.lib.sharp_defocus_map(
            C.addressof(gi), None if par is None else _sref(par), _p(sigma), _p(conf), _p(sparse), _sref(info)
        )  # fmt: skip
        return dict(rc=np.int32(self.legacy(rc)), sigma=sigma, conf=conf, sparse=sparse, **sdict(info))

    def subject_dfx_rgb(self, rgb, box, seed, cue):
        if not self.converted('defocus'):
            return super().subject_dfx_rgb(rgb, box, seed, cue)
        a = _contig(rgb, np.uint8)
        h, w = a.shape[:2]
        s = Subject()
        mask = np.zeros((h, w), np.uint8)
        sd = None if seed is None else _contig(seed, np.uint8)
        c, keep = self._cue(cue)
        how = C.c_int32(-7)
        im, b = self._rgb_img(a, w, h, 3 * w), _ibox(box)
        rc = self.lib.sharp_subject_dfx_rgb(
            C.addressof(im), C.addressof(b), _p(sd), None if c is None else _sref(c), _sref(s), _p(mask),
            C.addressof(how),
        )  # fmt: skip
        del keep
        return dict(rc=np.int32(self.legacy(rc)), how=np.int32(how.value), mask=mask, **sdict(s))


ADAPTERS = {3: Abi4, 4: Abi4}


def adapter(abi, lib):
    """the adapter object for a loaded library of this ABI"""
    if abi not in ADAPTERS:
        sys.exit(f'no parity adapter for ABI {abi} (have {sorted(ADAPTERS)})')
    return ADAPTERS[abi](lib)


# ---------------------------------------------------------------------------------------------- inputs
N_FRAMES = 12
RAW_FRAMES = (0, 6, 7)  # f100 frames of the RAW cases (ISO 4000, 6400, 2000)
RAW_WIN = 1024
_MEMO = {}


def _cache(*parts):
    p = _paths.data('parity', 'inputs', *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def _records():
    """the f100 frame records of inputs.json (first N_FRAMES), the burst paths"""
    import json

    with open(_paths.data('parity', 'inputs.json')) as f:
        j = json.load(f)
    recs = j['f100_first12'][:N_FRAMES]
    for r in recs:
        if r['n_af'] != 1 or ';' in r['af_boxes']:
            sys.exit(f'{r["name"]}: parity inputs expect single-box frames')
    return recs, j['pan_burst_first6']


def _decode(jpeg, mode, div):
    """Pillow decode of a JPEG at DCT scale 1/div (mode 'L' = luma only, 'RGB') -> uint8 array"""
    from PIL import Image

    im = Image.open(io.BytesIO(jpeg))
    w, h = im.size
    if div > 1:
        im.draft(mode, (-(-w // div), -(-h // div)))
    elif mode == 'L':
        im.draft('L', (w, h))
    im.load()
    a = np.asarray(im if im.mode == mode else im.convert(mode))
    if div > 1 and a.shape[:2] != (-(-h // div), -(-w // div)):
        sys.exit(f'Pillow did not decode at scale 1/{div}: got {a.shape}')
    return a


def _luma(rgb):
    """integer luma of an RGB array (numpy, deterministic)"""
    r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
    return ((77 * r + 150 * g + 29 * b + 128) >> 8).astype(np.uint8)


def _region(box, div, W, H, grow):
    """region (x0, y0, x1, y1) at 1/div scale around a full-image box grown by `grow` x its long side, and the box in it"""
    x0, y0, x1, y1 = box
    g = grow * max(x1 - x0, y1 - y0)
    R = (
        max(0, int((x0 - g) // div)),
        max(0, int((y0 - g) // div)),
        min(W, -int(-(x1 + g) // div)),
        min(H, -int(-(y1 + g) // div)),
    )
    rb = (int(x0 // div) - R[0], int(y0 // div) - R[1], -int(-x1 // div) - R[0], -int(-y1 // div) - R[1])
    return R, rb


def ellipse(shape, box):
    """255 inside the ellipse inscribed in box (x0, y0, x1, y1) of a (h, w) mask"""
    h, w = shape
    x0, y0, x1, y1 = box
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, max((x1 - x0) / 2, 1), max((y1 - y0) / 2, 1)
    return (((xx + 0.5 - cx) / rx) ** 2 + ((yy + 0.5 - cy) / ry) ** 2 <= 1).astype(np.uint8) * 255


def frames(ad):
    """the 12 f100 frames: SimpleNamespace(name, path, iso, box, jpeg, crop, cbox, corg, rgb, rbox, gray2)"""
    if 'frames' in _MEMO:
        return _MEMO['frames']
    recs, _ = _records()
    out = []
    for k, r in enumerate(recs):
        box = tuple(int(v) for v in r['af_boxes'].split(','))
        jp = _cache('jpeg', r['name'] + '.jpg')
        if not os.path.exists(jp):
            data = ad.cr3_jpeg_bytes(r['path'])
            if data is None:
                sys.exit(f'cannot extract the embedded JPEG of {r["path"]}')
            with open(jp + '.part', 'wb') as f:
                f.write(data)
            os.replace(jp + '.part', jp)
        with open(jp, 'rb') as f:
            jpeg = f.read()
        npz = _cache('frame', f'{k:02d}.npz')
        W, H = r['img_w'], r['img_h']
        if not os.path.exists(npz):
            crop_org = (max(0, box[0] - 32) & ~1, max(0, box[1] - 32) & ~1)
            crop_end = (min(W, box[2] + 32), min(H, box[3] + 32))
            gray = _decode(jpeg, 'L', 1)
            crop = gray[crop_org[1] : crop_end[1], crop_org[0] : crop_end[0]].copy()
            rgb4 = _decode(jpeg, 'RGB', 4)
            R, rb = _region(box, 4, rgb4.shape[1], rgb4.shape[0], 1.0)
            g2 = _decode(jpeg, 'L', 2)
            np.savez(
                npz + '.part.npz',
                crop=crop, corg=crop_org, rgb=rgb4[R[1] : R[3], R[0] : R[2]], rgb4=rgb4, R=R,
                gray2=g2[2 * R[1] : 2 * R[3], 2 * R[0] : 2 * R[2]],
            )  # fmt: skip
            os.replace(npz + '.part.npz', npz)
        z = np.load(npz)
        corg = tuple(int(v) for v in z['corg'])
        R = tuple(int(v) for v in z['R'])
        rb = (int(box[0] // 4) - R[0], int(box[1] // 4) - R[1], -int(-box[2] // 4) - R[0], -int(-box[3] // 4) - R[1])
        out.append(
            types.SimpleNamespace(
                name=r['name'], path=r['path'], iso=float(r['iso']), box=box, W=W, H=H, jpeg=jpeg,
                crop=z['crop'], corg=corg, cbox=(box[0] - corg[0], box[1] - corg[1], box[2] - corg[0], box[3] - corg[1]),
                rgb=z['rgb'], rbox=rb, rect=R, rgb4=z['rgb4'], gray2=z['gray2'],
            )
        )  # fmt: skip
    _MEMO['frames'] = out
    return out


def burst(ad):
    """the pan burst: SimpleNamespace(paths, boxes, g4 (6, h, w), g8, cb, cr, rgb4 not kept)"""
    if 'burst' in _MEMO:
        return _MEMO['burst']
    _, paths = _records()
    boxes = [(3000, 2000, 5000, 3600)] * len(
        paths
    )  # the burst frames have no AF box in inputs.json: a fixed central box
    npz = _cache('burst.npz')
    if not os.path.exists(npz):
        g4, g8, cb, cr = [], [], [], []
        for p in paths:
            data = ad.cr3_jpeg_bytes(p)
            if data is None:
                sys.exit(f'cannot extract the embedded JPEG of {p}')
            g4.append(_decode(data, 'L', 4))
            g8.append(_decode(data, 'L', 8))
            rgb = _decode(data, 'RGB', 4).astype(np.float64)
            r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
            cbp = np.clip(np.floor(128 - 0.168736 * r - 0.331264 * g + 0.5 * b + 0.5), 0, 255).astype(np.uint8)
            crp = np.clip(np.floor(128 + 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5), 0, 255).astype(np.uint8)
            cb.append(cbp[::2, ::2])
            cr.append(crp[::2, ::2])
        np.savez(npz + '.part.npz', g4=np.stack(g4), g8=np.stack(g8), cb=np.stack(cb), cr=np.stack(cr))
        os.replace(npz + '.part.npz', npz)
    z = np.load(npz)
    out = types.SimpleNamespace(paths=paths, boxes=boxes, g4=z['g4'], g8=z['g8'], cb=z['cb'], cr=z['cr'])
    _MEMO['burst'] = out
    return out


def raw(ad):
    """RAW windows of RAW_FRAMES: list of SimpleNamespace(name, iso, win, ob, cfa, black, gain)"""
    if 'raw' in _MEMO:
        return _MEMO['raw']
    npz = _cache('raw.npz')
    recs, _ = _records()
    if not os.path.exists(npz):
        sys.path.insert(0, os.environ.get('CRXFAST_PY') or _paths.data('build', 'ref', 'crxfast-src', 'python'))
        os.environ.setdefault('CRXFAST_LIB', _paths.data('build', 'ref', 'crxfast', 'libcrxfast.so'))
        import crxfast

        lib = crxfast.load()
        arrs = {}
        for j, k in enumerate(RAW_FRAMES):
            r = recs[k]
            h = crxfast.open(lib, r['path'])
            i = crxfast.info(lib, h)
            box = [int(v) for v in r['af_boxes'].split(',')]
            cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
            x0 = min(max(i.cleft, (i.cleft + cx - RAW_WIN // 2) & ~1), i.raw_width - RAW_WIN) & ~1
            y0 = min(max(i.ctop, (i.ctop + cy - RAW_WIN // 2) & ~1), i.raw_height - RAW_WIN) & ~1
            arrs[f'win{j}'] = crxfast.decode_window(lib, h, x0, y0, x0 + RAW_WIN, y0 + RAW_WIN)
            arrs[f'ob{j}'] = crxfast.decode_window(lib, h, i.cleft, 0, i.cleft + 512, 128)
            fc = lambda rr, cc, flt=i.filters: (flt >> ((((rr << 1) & 14) + (cc & 1)) << 1)) & 3
            red = next((rr, cc) for rr in (0, 1) for cc in (0, 1) if fc(rr, cc) == 0)
            cm = list(i.cam_mul)
            arrs[f'meta{j}'] = np.array([(red[0] << 1) | red[1], i.iso, *list(i.canon_black), *cm], np.float64)
            crxfast.close(lib, h)
        np.savez(npz + '.part.npz', **arrs)
        os.replace(npz + '.part.npz', npz)
    z = np.load(npz)
    out = []
    for j, k in enumerate(RAW_FRAMES):
        m = z[f'meta{j}']
        cm = m[6:10]  # cam_mul R, G, B, G2 (Magpie: per-plane gains R, G1, G2, B over the green)
        gain = np.array([cm[0], cm[1], cm[3], cm[2]]) / cm[1]
        out.append(
            types.SimpleNamespace(
                name=recs[k]['name'], iso=float(m[1]), win=z[f'win{j}'], ob=z[f'ob{j}'], cfa=int(m[0]),
                black=m[2:6].copy(), gain=gain,
            )
        )  # fmt: skip
    _MEMO['raw'] = out
    return out


# ---------------------------------------------------------------------------------------------- cases
def _put(out, prefix, d):
    out.update({prefix + k: v for k, v in d.items()})


def _per_frame(ad, fn, which=None):
    out = {}
    for k, v in enumerate(frames(ad)):
        if which is None or k in which:
            _put(out, f'{k:02d}.', fn(v))
    return out


def case_versions(ad):
    out = ad.versions()
    for i in range(-1, 9):
        out[f'band_name_{i}'] = ad.band_name(i)
    return out


def case_model(ad):
    out = {}
    for w in ('default', 'legacy', 'get'):
        _put(out, w + '.', ad.model(w))
    return out


def case_classify(ad):
    """classify measured features of every frame, with and without ISO, and a grid of synthetic features covering every band"""
    out = {}
    for k, v in enumerate(frames(ad)):
        feat = ad.measure_u8(v.crop, v.cbox, v.iso)
        _put(out, f'{k:02d}.iso.', ad.classify(feat, v.iso))
        _put(out, f'{k:02d}.noiso.', ad.classify(feat, 0.0))
    base = ad.measure_u8(frames(ad)[0].crop, frames(ad)[0].cbox, frames(ad)[0].iso)
    n = 0
    for es in (0.0, 0.05, 0.12, 0.2, 0.35, 0.6):
        for hf in (-1.0, 0.5, 2.5):
            for ob in (float('nan'), 0.8, 3.0):
                f = dict(base)
                f.update(es_c50=np.float32(es), es_n50=np.float32(es * 0.9), es_q75=np.float32(es), hf_n=np.float32(hf),
                         hp_n=np.float32(hf), hf_snr=np.float32(hf), hp_snr=np.float32(hf), ob_q25=np.float32(ob),
                         ob_med=np.float32(ob), ob_n=np.int32(60))  # fmt: skip
                _put(out, f'syn{n:02d}.', ad.classify(f, 3200.0))
                n += 1
    for tiles in (0, 3):
        f = dict(base)
        f.update(tiles_c=np.int32(tiles), tiles_n=np.int32(tiles), tiles=np.int32(tiles), band=np.int32(0))
        _put(out, f'tiles{tiles}.', ad.classify(f, 1600.0))
    return out


def case_measure_u8(ad):
    return _per_frame(ad, lambda v: ad.measure_u8(v.crop, v.cbox, v.iso))


def case_measure_f32(ad):
    return _per_frame(ad, lambda v: ad.measure_f32(v.crop.astype(np.float32), v.cbox, v.iso))


def case_measure_u8_layout(ad):
    """row stride larger than the width, and a bottom-up (negative stride) view"""
    out = {}
    for k in (0, 5, 9):
        v = frames(ad)[k]
        h, w = v.crop.shape
        padded = np.zeros((h, w + 37), np.uint8)
        padded[:, :w] = v.crop
        _put(out, f'{k:02d}.pad.', ad.measure_u8(padded[:, :w], v.cbox, v.iso))
        flip = v.crop[::-1]
        fb = (v.cbox[0], h - v.cbox[3], v.cbox[2], h - v.cbox[1])
        _put(out, f'{k:02d}.flip.', ad.measure_u8(flip, fb, v.iso))
        _put(out, f'{k:02d}.noiso.', ad.measure_u8(v.crop, v.cbox, 0.0))
    return out


def case_measure_errors(ad):
    """error returns: small box, non-finite float input, bad JPEG, missing file, bad regions, too small windows"""
    out = {}
    v = frames(ad)[0]
    out['small_box'] = ad.measure_u8(v.crop, (100, 100, 120, 120), v.iso)['rc']
    f = v.crop.astype(np.float32)
    f[v.cbox[1] + 40, v.cbox[0] + 40] = np.nan
    out['nan_f32'] = ad.measure_f32(f, v.cbox, v.iso)['rc']
    out['bad_jpeg'] = ad.measure_jpeg(b'not a jpeg at all' * 8, (0, 0, 100, 100), 100.0)['rc']
    out['jpeg_size_bad'] = ad.jpeg_size(b'not a jpeg at all' * 8)['rc']
    out['missing_cr3'] = ad.measure_cr3('/nonexistent/parity/none.CR3', (0, 0, 100, 100), 100.0)['rc']
    out['luma_outside'] = ad.jpeg_luma(v.jpeg, (v.W - 10, 0, v.W + 50, 40))['rc']
    out['subject_neg_stride'] = ad.subject_rgb_neg_stride(v.rgb, v.rbox)['rc']
    out['mask_empty'] = ad.measure_mask_u8(v.gray2, np.zeros_like(v.gray2), v.iso)['rc']
    ob = np.zeros((4, 4), np.uint16)
    out['raw_small'] = ad.raw_lum_features(ob, 0, [0] * 4, [1] * 4, 800.0)['rc']
    out['dn_small'] = ad.raw_denoise_grey(np.zeros((32, 32), np.uint16), 0, [0] * 4, [1] * 4, [1] * 4, 800.0)['rc']
    b = burst(ad)
    small = np.zeros((40, 40), np.uint8)
    out['klt_small'] = ad.klt_run([small, small])['rc_open']
    out['pdiff_small'] = ad.pdiff_run([small, small])['rc_open']
    out['mh_small'] = ad.motion_mh(small, small)['rc']
    out['track_nofit'] = ad.track_match(small, b.g8[0][:100, :100], None, 20, 20, 5, 5, [1.0])['rc']
    return out


def case_measure_debug_u8(ad):
    return _per_frame(ad, lambda v: ad.measure_debug_u8(v.crop, v.cbox, v.iso), which=range(0, N_FRAMES, 2))


def case_measure_debug_f32(ad):
    return _per_frame(ad, lambda v: ad.measure_debug_f32(v.crop.astype(np.float32), v.cbox, v.iso), which=(1, 5, 10))


def case_measure_jpeg(ad):
    return _per_frame(ad, lambda v: ad.measure_jpeg(v.jpeg, v.box, v.iso))


def case_jpeg_size(ad):
    return _per_frame(ad, lambda v: ad.jpeg_size(v.jpeg))


def case_jpeg_luma_u8(ad):
    """the measure crop region, with a padded row stride, a region at an odd origin, and the whole of a small corner"""
    out = {}
    for k, v in enumerate(frames(ad)):
        x0, y0 = v.corg
        h, w = v.crop.shape
        r = ad.jpeg_luma(v.jpeg, (x0, y0, x0 + w, y0 + h))
        out[f'{k:02d}.rc'], out[f'{k:02d}.luma'] = r['rc'], r['luma']
        if k % 3 == 0:
            r = ad.jpeg_luma(v.jpeg, (x0 + 1, y0 + 3, x0 + 301, y0 + 203), pad=11)
            out[f'{k:02d}.odd.rc'], out[f'{k:02d}.odd.luma'] = r['rc'], r['luma']
            r = ad.jpeg_luma(v.jpeg, (0, 0, 64, 48))
            out[f'{k:02d}.corner.rc'], out[f'{k:02d}.corner.luma'] = r['rc'], r['luma']
    return out


def case_measure_cr3(ad):
    return _per_frame(ad, lambda v: ad.measure_cr3(v.path, v.box, v.iso))


def case_cr3_jpeg(ad):
    return _per_frame(ad, lambda v: ad.cr3_jpeg(v.path))


def _batch(ad, threads):
    fs = frames(ad)
    return ad.measure_cr3_batch([v.path for v in fs], [v.box for v in fs], [v.iso for v in fs], threads)


def case_measure_cr3_batch_t1(ad):
    return _batch(ad, 1)


def case_measure_cr3_batch_t4(ad):
    return _batch(ad, 4)


def _mask_of(sub, rshape, rbox):
    """finder mask, or the ellipse of the box when the finder separated nothing"""
    if sub['conf'] > 0 and sub['area'] > 64:
        return sub['mask']
    return ellipse(rshape, rbox)


def case_subject_rgb(ad):
    def one(v):
        out = ad.subject_rgb(v.rgb, v.rbox)
        out['pad.rc'] = ad.subject_rgb(v.rgb, v.rbox, stride_pad=9)['rc']
        return out

    return _per_frame(ad, one)


def _seed(ad, v):
    """a detector-like seed: the finder's mask on the box grown by half (not the same subject region as the AF box)"""
    x0, y0, x1, y1 = v.rbox
    gx, gy = (x1 - x0) // 4, (y1 - y0) // 4
    h, w = v.rgb.shape[:2]
    b2 = (max(0, x0 - gx), max(0, y0 - gy), min(w, x1 + gx), min(h, y1 + gy))
    sub = ad.subject_rgb(v.rgb, b2)
    return _mask_of(sub, v.rgb.shape[:2], v.rbox), sub


def case_subject_rgb_seeded(ad):
    def one(v):
        seed, _ = _seed(ad, v)
        ys, xs = np.nonzero(seed)
        sb = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        out = ad.subject_rgb_seeded(v.rgb, sb, seed)
        _put(out, 'noseed.', ad.subject_rgb_seeded(v.rgb, v.rbox, None))
        return out

    return _per_frame(ad, one)


def case_subject_rgb_hybrid(ad):
    def one(v):
        seed, _ = _seed(ad, v)
        ys, xs = np.nonzero(seed)
        sb = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        cam = ad.subject_rgb(v.rgb, v.rbox)
        out = ad.subject_rgb_hybrid(v.rgb, sb, seed, cam['mask'] if cam['conf'] > 0 else None)
        _put(out, 'nocam.', ad.subject_rgb_hybrid(v.rgb, sb, seed, None))
        return out

    return _per_frame(ad, one)


def _cue_for(ad, v, step=4):
    """a defocus cue from the grey of the finder's region (map in region px, the whole region covered)"""
    gray = _luma(v.rgb)
    m = ad.defocus_map_u8(gray, {'step': step})
    cue = {k: x for k, x in ad.defocus_cue_default().items() if k != 'rect'}
    cue['map'] = m['sigma']
    return cue


def case_subject_dfx_rgb(ad):
    def one(v):
        cue = _cue_for(ad, v)
        out = ad.subject_dfx_rgb(v.rgb, v.rbox, None, cue)
        seed, _ = _seed(ad, v)
        ys, xs = np.nonzero(seed)
        sb = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        _put(out, 'seeded.', ad.subject_dfx_rgb(v.rgb, sb, seed, cue))
        _put(out, 'nocue.', ad.subject_dfx_rgb(v.rgb, v.rbox, None, None))
        return out

    return _per_frame(ad, one, which=range(0, N_FRAMES, 2))


def _mask_inputs(ad, v):
    """gray2 of the region, the finder mask upsampled onto it, an exclude mask (left third of the subject)"""
    sub = ad.subject_rgb(v.rgb, v.rbox)
    m = _mask_of(sub, v.rgb.shape[:2], v.rbox)
    m2 = np.repeat(np.repeat(m, 2, 0), 2, 1)
    _ys, xs = np.nonzero(m2)
    cut = xs.min() + (xs.max() - xs.min()) // 3
    ex = m2.copy()
    ex[:, cut:] = 0
    return m2, ex


def case_measure_mask_u8(ad):
    def one(v):
        m2, _ = _mask_inputs(ad, v)
        return ad.measure_mask_u8(v.gray2, m2, v.iso)

    return _per_frame(ad, one)


def case_mask_debug_u8(ad):
    def one(v):
        m2, _ = _mask_inputs(ad, v)
        return ad.measure_mask_debug_u8(v.gray2, m2, v.iso)

    return _per_frame(ad, one, which=(0, 4, 8))


def case_mask_ex_u8(ad):
    def one(v):
        m2, ex = _mask_inputs(ad, v)
        out = {}
        _put(out, 'f0.', ad.measure_mask_ex_u8(v.gray2, m2, None, v.iso, 0))
        _put(out, 'rej.', ad.measure_mask_ex_u8(v.gray2, m2, ex, v.iso, 1))
        _put(out, 'keep.', ad.measure_mask_ex_u8(v.gray2, m2, None, v.iso, 3))
        _put(out, 'dbg.', ad.measure_mask_ex_u8(v.gray2, m2, ex, v.iso, 1, tiles_cap=8, with_debug=True))
        return out

    return _per_frame(ad, one, which=(0, 4, 8))


def case_raw_noise_table(ad):
    out = ad.raw_noise_table()
    for iso in (float('nan'), -1.0, 0.0, 50.0, 100.0, 160.0, 400.0, 1600.0, 4000.0, 6400.0, 12800.0, 51200.0, 1e6):
        out[f'a.{iso}'] = ad.raw_noise_a(iso)
    tab = ([100.0, 800.0, 3200.0], [0.5, 2.0, 9.0])
    for iso in (50.0, 100.0, 450.0, 3200.0, 9000.0):
        out[f'custom.{iso}'] = ad.raw_noise_a(iso, tab)
    out['bad_table'] = ad.raw_noise_a(400.0, ([100.0, 100.0], [1.0, 2.0]))
    return out


def case_raw_noise_a(ad):
    out = {}
    for j, r in enumerate(raw(ad)):
        out[f'{j}.default'] = ad.raw_noise_a(r.iso)
        out[f'{j}.custom'] = ad.raw_noise_a(r.iso, ([200.0, 1600.0, 12800.0], [0.8, 3.0, 20.0]))
    return out


def case_raw_ob_variance(ad):
    out = {}
    for j, r in enumerate(raw(ad)):
        _put(out, f'{j}.', ad.raw_ob_variance(r.ob, r.cfa))
        _put(out, f'{j}.crop.', ad.raw_ob_variance(r.ob[:50, :70], r.cfa))
    return out


def _ob_var(ad, r):
    return ad.raw_ob_variance(r.ob, r.cfa)['var']


def case_raw_lum_features(ad):
    out = {}
    for j, r in enumerate(raw(ad)):
        ov = _ob_var(ad, r)
        for t in (1, 0, 4):
            _put(out, f'{j}.t{t}.', ad.raw_lum_features(r.win, r.cfa, r.black, ov, r.iso, None, t))
        tab = ([100.0, 1600.0, 12800.0], [0.6, 2.5, 18.0])
        _put(out, f'{j}.table.', ad.raw_lum_features(r.win, r.cfa, r.black, ov, r.iso, tab, 1))
        _put(out, f'{j}.odd.', ad.raw_lum_features(r.win[:777, :901], r.cfa, r.black, ov, r.iso, None, 1))
    return out


def case_raw_denoise_grey(ad):
    out = {}
    for j, r in enumerate(raw(ad)):
        ov = _ob_var(ad, r)
        _put(out, f'{j}.', ad.raw_denoise_grey(r.win, r.cfa, r.black, r.gain, ov, r.iso))
    r = raw(ad)[0]
    ov = _ob_var(ad, r)
    win = r.win[:512, :512]
    out.update({'dp.' + k: v for k, v in ad.dn_params_default().items()})
    variants = {
        't4': (None, 4),
        't0': (None, 0),
        'g1g2': ({'est': 1, 'gain': 1, 'mono': 1, 'smooth': 0, 'calib': 0, 'dc': 1, 'sectors': 4}, 1),
        'psub': (
            {'est': 3, 'gain': 2, 'smooth': 2, 'sectors': 16, 'k_sig': 1.0, 'nscale': 1.2, 'taper': 0.1, 'wmin': 0.1},
            1,
        ),
        'id': ({'gain': 4}, 1),
        'one': ({'gain': 3, 'est': 2}, 1),
    }
    for name, (p, t) in variants.items():
        _put(out, f'v.{name}.', ad.raw_denoise_grey(win, r.cfa, r.black, r.gain, ov, r.iso, None, p, t))
    return out


def _templates(ad):
    """track inputs: the template of burst frame t (its box at 1/8 scale, elliptic weights) searched in frame t + 1"""
    b = burst(ad)
    for t in range(5):
        x0, y0, x1, y1 = (round(v / 8) for v in b.boxes[t])
        tm = b.g8[t][y0:y1, x0:x1]
        w = ellipse(tm.shape, (0, 0, tm.shape[1], tm.shape[0]))
        yield t, b.g8[t + 1], tm, w, (x0 + x1) / 2, (y0 + y1) / 2


def case_track_match(ad):
    out = {}
    for t, img, tm, w, cx, cy in _templates(ad):
        sc = [0.9, 1.0, 1.1]
        _put(out, f'{t}.w.', ad.track_match(img, tm, w, cx, cy, 40, 40, sc))
        _put(out, f'{t}.now.', ad.track_match(img, tm, None, cx, cy, 40, 40, sc))
        _put(out, f'{t}.s1.', ad.track_match(img, tm, w, cx, cy, 90, 60, [1.0]))
    return out


def case_track_peaks(ad):
    out = {}
    for t, img, tm, w, cx, cy in _templates(ad):
        _put(out, f'{t}.k4.', ad.track_peaks(img, tm, w, cx, cy, 80, 80, [0.9, 1.0, 1.1], 4))
        _put(out, f'{t}.k1.', ad.track_peaks(img, tm, None, cx, cy, 40, 40, [1.0], 1))
    return out


def case_motion_mh(ad):
    b = burst(ad)
    out = {}
    out.update({'dp.' + k: v for k, v in ad.mh_params_default().items()})
    for t in range(5):
        _put(out, f'{t}.def.', ad.motion_mh(b.g4[t], b.g4[t + 1]))
    _put(out, '0.hyps2.', ad.motion_mh(b.g4[0], b.g4[1], {'hyps': 2, 'block': 32, 'step': 16, 'jitter': 2}))
    _put(out, '2.hyps5.', ad.motion_mh(b.g4[2], b.g4[3], {'hyps': 5, 'ncc_min': 0.4, 'margin': 0.1}))
    return out


def case_klt_default(ad):
    out = {'dp.' + k: v for k, v in ad.klt_params_default().items()}
    out.update(ad.klt_run(burst(ad).g4))
    return out


def case_klt_tryall(ad):
    return ad.klt_run(burst(ad).g4, {'try_all': 1, 'seeds': 2, 'cell': 48, 'win': 11, 'levels': 3})


def case_pdiff_default(ad):
    out = {'dp.' + k: v for k, v in ad.pdiff_params_default().items()}
    out.update(ad.pdiff_run(burst(ad).g4, {'keep_maps': 2}, threads=1, auto_seed=True, residual=True))
    return out


def case_pdiff_threads4(ad):
    return ad.pdiff_run(burst(ad).g4, {'keep_maps': 1}, threads=4, auto_seed=True)


def case_pdiff_seeded(ad):
    b = burst(ad)
    seeds = [(0, [v / 4 for v in b.boxes[0]]), (3, [v / 4 for v in b.boxes[3]])]
    chroma = list(zip(b.cb, b.cr))
    out = ad.pdiff_run(
        b.g4, {'keep_maps': 1, 'hyps': 2, 'min3': 0, 'feat_gate': 60.0, 'pick': 0}, 0, seeds, False, chroma
    )
    _put(
        out,
        'min3.',
        ad.pdiff_run(b.g4, {'keep_maps': 1, 'hyps': 3, 'pan_reduce': 4, 'cell': 8}, 1, seeds[:1], True, None),
    )
    return out


def case_crawl_at(ad):
    def one(v):
        box = [c / 4 for c in v.box]
        out = ad.crawl_at(v.rgb4, None, box, 1.0, 0.25, 256, 48, 48)
        sh = max(box[2] - box[0], box[3] - box[1]) * 0.05
        box2 = [box[0] + sh, box[1] - sh, box[2] + sh, box[3] - sh]
        _put(out, 'prior.', ad.crawl_at(v.rgb4, out['mask'], box2, 0.5, 0.1, 128, 48, 48))
        return out

    return _per_frame(ad, one, which=(0, 3, 6, 9))


def case_crawl_at_dfx(ad):
    def one(v):
        box = [c / 4 for c in v.box]
        R = v.rect
        cue = _cue_for(ad, v)
        cue['rect'] = np.array([R[0], R[1], R[2], R[3]], np.float32)
        out = ad.crawl_at(v.rgb4, None, box, 1.0, 0.25, 256, 48, 48, cue)
        _put(out, 'nomap.', ad.crawl_at(v.rgb4, None, box, 1.0, 0.25, 256, 48, 48, dict(cue, map=None)))
        return out

    return _per_frame(ad, one, which=(0, 3, 6, 9))


def case_defocus_map_u8(ad):
    def one(v):
        out = ad.defocus_map_u8(v.crop)
        _put(out, 'explicit.', ad.defocus_map_u8(v.crop, {}))
        _put(out, 'edge.', ad.defocus_map_u8(v.crop, {'method': 0, 'step': 2, 'noise_q': 1.0, 'min_neigh': 2}))
        _put(out, 'rr8.', ad.defocus_map_u8(v.crop, {'step': 8, 'rr_win': 7, 'noise_sigma': 2.5, 'fill_iters': 3}))
        return out

    return _per_frame(ad, one, which=(0, 4, 8))


def case_params_default(ad):
    """every *_params_default and the defocus cue default"""
    out = {}
    _put(out, 'dn.', ad.dn_params_default())
    _put(out, 'mh.', ad.mh_params_default())
    _put(out, 'klt.', ad.klt_params_default())
    _put(out, 'pdiff.', ad.pdiff_params_default())
    _put(out, 'defocus.', ad.defocus_params_default())
    _put(out, 'cue.', ad.defocus_cue_default())
    return out


def _model_set_case(ad):
    """measure with a changed model and restore the previous one (the library keeps one global model)"""
    prev = ad.model('get')
    f = frames(ad)[0]
    out = {}
    try:
        feat = ad.measure_u8(f.crop, f.cbox, f.iso)
        for kind in range(3):
            m = ad.model('default')
            m['kind'] = np.int32(kind)
            m['b0'] = m['b0'] + np.float32(0.25)
            m['t_sharp'] = np.float32(0.7)
            ad.model_set(m)
            _put(out, f'kind{kind}.get.', ad.model('get'))
            _put(out, f'kind{kind}.classify.', ad.classify(feat, f.iso))
            _put(out, f'kind{kind}.measure.', ad.measure_u8(f.crop, f.cbox, f.iso))
        ad.model_set(ad.model('legacy'))
        _put(out, 'legacy.measure.', ad.measure_u8(f.crop, f.cbox, f.iso))
    finally:
        ad.model_set(prev)
    return out


CASES = [
    ('versions', case_versions),
    ('model_get', case_model),
    ('model_set', _model_set_case),
    ('params_default', case_params_default),
    ('classify', case_classify),
    ('measure_u8', case_measure_u8),
    ('measure_f32', case_measure_f32),
    ('measure_u8_layout', case_measure_u8_layout),
    ('measure_errors', case_measure_errors),
    ('measure_debug_u8', case_measure_debug_u8),
    ('measure_debug_f32', case_measure_debug_f32),
    ('measure_jpeg', case_measure_jpeg),
    ('jpeg_size', case_jpeg_size),
    ('jpeg_luma_u8', case_jpeg_luma_u8),
    ('measure_cr3', case_measure_cr3),
    ('cr3_jpeg', case_cr3_jpeg),
    ('measure_cr3_batch_t1', case_measure_cr3_batch_t1),
    ('measure_cr3_batch_t4', case_measure_cr3_batch_t4),
    ('subject_rgb', case_subject_rgb),
    ('subject_rgb_seeded', case_subject_rgb_seeded),
    ('subject_rgb_hybrid', case_subject_rgb_hybrid),
    ('subject_dfx_rgb', case_subject_dfx_rgb),
    ('measure_mask_u8', case_measure_mask_u8),
    ('mask_debug_u8', case_mask_debug_u8),
    ('mask_ex_u8', case_mask_ex_u8),
    ('raw_noise_table', case_raw_noise_table),
    ('raw_noise_a', case_raw_noise_a),
    ('raw_ob_variance', case_raw_ob_variance),
    ('raw_lum_features', case_raw_lum_features),
    ('raw_denoise_grey', case_raw_denoise_grey),
    ('track_match', case_track_match),
    ('track_peaks', case_track_peaks),
    ('motion_mh', case_motion_mh),
    ('klt_default', case_klt_default),
    ('klt_tryall', case_klt_tryall),
    ('pdiff_default', case_pdiff_default),
    ('pdiff_threads4', case_pdiff_threads4),
    ('pdiff_seeded', case_pdiff_seeded),
    ('crawl_at', case_crawl_at),
    ('crawl_at_dfx', case_crawl_at_dfx),
    ('defocus_map_u8', case_defocus_map_u8),
]


# ---------------------------------------------------------------------------------------------- layout self-test
LAYOUT_ALIASES = {'RawFeat': 'sharp_rawfeat'}  # DSL structure name -> C name where it is not sharp_ + snake_case


def _c_name(dsl_name):
    """C structure name of a DSL structure: sharp_ + snake_case of the CamelCase name, unless aliased"""
    import re

    return LAYOUT_ALIASES.get(dsl_name) or 'sharp_' + re.sub(r'(?<!^)(?=[A-Z])', '_', dsl_name).lower()


def header_structs(text):
    """{C structure name: [field names in order]} of every `typedef struct name { ... } name;` of a header's text.
    Comments are removed first; a declaration `type a, *b, c[4];` gives a, b, c. Opaque typedefs (no body) are skipped."""
    import re

    text = re.sub(r'/\*.*?\*/', ' ', text, flags=re.DOTALL)
    text = re.sub(r'//[^\n]*', ' ', text)
    out = {}
    for m in re.finditer(r'typedef\s+struct\s+(\w+)\s*\{(.*?)\}\s*(\w+)\s*;', text, flags=re.DOTALL):
        names = []
        for decl in m.group(2).split(';'):
            decl = decl.strip()
            if not decl:
                continue
            parts = decl.split(',')
            first = re.search(r'(\w+)\s*(\[[^\]]*\])*\s*$', parts[0].strip())
            names.append(first.group(1))
            for p in parts[1:]:
                names.append(re.search(r'(\w+)\s*(\[[^\]]*\])*\s*$', p.strip()).group(1))
        out[m.group(3)] = names
    return out


def _header_text(include_dir, name, seen=None):
    """Text of <include_dir>/<name> with every `#include "..."` of the public headers replaced by the text of that
    header (once each), so the umbrella sharp.h and the per-domain headers under sharp/ read as one."""
    import re

    seen = set() if seen is None else seen
    path = os.path.normpath(os.path.join(include_dir, name))
    if path in seen:
        return ''
    seen.add(path)
    with open(path) as f:
        text = f.read()
    base = os.path.dirname(name)

    def sub(m):
        inc = os.path.normpath(os.path.join(base, m.group(1)))
        return _header_text(include_dir, inc, seen) if os.path.exists(os.path.join(include_dir, inc)) else ''

    return re.sub(r'^[ \t]*#include\s+"([^"]+)"[^\n]*$', sub, text, flags=re.MULTILINE)


def _imgcore_includes(include_dir):
    """-I flags for the imgcore headers sharp.h includes: $IMGCORE_DIR/include, else the imgcore checkout beside the sharplib checkout"""
    cands = []
    if os.environ.get('IMGCORE_DIR'):
        cands.append(os.path.join(os.environ['IMGCORE_DIR'], 'include'))
    root = os.path.dirname(os.path.abspath(include_dir))
    cands += [
        os.path.join(os.path.dirname(root), 'imgcore', 'include'),
        os.path.join(root, '..', '..', '..', '..', 'imgcore', 'include'),
    ]
    return ['-I' + c for c in cands if os.path.isdir(os.path.join(c, 'imgcore'))][:1]


def layout_check(include_dir):
    """Compile a C probe against <include_dir>/sharp.h (and the sharp/*.h it includes) that prints sizeof and offsetof of every field of every
    structure of the header, and compare with the ctypes structures of the DSL. Prints `OK <struct> <size>` or
    `BAD <struct> <field> ...` per structure; returns the number of bad structures (0 = the DSL matches the header)."""
    import subprocess

    hs = header_structs(_header_text(include_dir, 'sharp.h'))
    dsl = {_c_name(k): v for k, v in _STRUCTS.items()}
    lines = ['#include <stdio.h>', '#include <stddef.h>', '#include "sharp.h"', 'int main(void) {']
    for s, names in hs.items():
        lines.append(f'  printf("S {s} %zu\\n", sizeof({s}));')
        for n in names:
            lines.append(f'  printf("F {s} {n} %zu %zu\\n", offsetof({s}, {n}), sizeof((({s} *)0)->{n}));')
    lines += ['  return 0;', '}']
    tmp = _paths.data('parity', 'tmp')
    os.makedirs(tmp, exist_ok=True)
    src, exe = os.path.join(tmp, 'layout_probe.c'), os.path.join(tmp, 'layout_probe')
    with open(src, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    r = subprocess.run(
        [os.environ.get('CC', 'cc'), '-I' + include_dir, *_imgcore_includes(include_dir), '-o', exe, src],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode:
        sys.exit('layout probe does not compile:\n' + r.stderr)
    probe = subprocess.run([exe], capture_output=True, text=True, check=True).stdout.splitlines()
    size, fields = {}, {}
    for ln in probe:
        t = ln.split()
        if t[0] == 'S':
            size[t[1]] = int(t[2])
        else:
            fields.setdefault(t[1], {})[t[2]] = (int(t[3]), int(t[4]))
    bad = 0
    for s in hs:
        msgs = []
        cls = dsl.get(s)
        if cls is None:
            msgs.append(f'BAD {s} <no DSL structure>')
        else:
            if C.sizeof(cls) != size[s]:
                msgs.append(f'BAD {s} <size> header={size[s]} dsl={C.sizeof(cls)}')
            dfields = {n: (getattr(cls, n).offset, C.sizeof(t)) for n, t in cls._fields_}
            for n in hs[s]:
                if n not in dfields:
                    msgs.append(f'BAD {s} {n} missing in DSL (header offset={fields[s][n][0]} size={fields[s][n][1]})')
                elif dfields[n] != fields[s][n]:
                    msgs.append(f'BAD {s} {n} header offset,size={fields[s][n]} dsl={dfields[n]}')
            for n in dfields:
                if n not in hs[s]:
                    msgs.append(f'BAD {s} {n} not in header')
        for m in msgs:
            print(m)
        if msgs:
            bad += 1
        else:
            print(f'OK {s} {size[s]}')
    for k in dsl:
        if k not in hs:
            print(f'BAD {k} <DSL structure not in header>')
            bad += 1
    return bad
