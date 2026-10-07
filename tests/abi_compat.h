/* Test-only wrappers over the ABI 4 exports: they keep the argument lists the tests were written with (image
 * pointer, size, stride, box array) and build the ic_image / ic_box. */
#ifndef SHARP_TESTS_ABI_COMPAT_H
#define SHARP_TESTS_ABI_COMPAT_H

#include "sharp.h"

/* the path in use, or a negative status */
static inline int t_get_isa(void)
{
    int32_t v = 0;
    ic_status rc = sharp_get_isa(&v);
    return rc == IC_OK ? v : rc;
}
/* 1 when the CPU can run that path */
static inline int t_isa_available(int isa)
{
    int32_t v = 0;
    return sharp_isa_available(isa, &v) == IC_OK ? v : 0;
}
/* the path now in use, or a negative status */
static inline int t_set_isa(int isa)
{
    int32_t v = 0;
    ic_status rc = sharp_set_isa(isa, &v);
    return rc == IC_OK ? v : rc;
}


/* an 8-bit or float grey image over caller memory (stride in elements) */
static inline ic_image t_grey_u8(const uint8_t *p, int w, int h, ptrdiff_t stride)
{
    ic_image im = {(void *)p, w, h, stride, IC_U8, IC_GREY};
    return im;
}
static inline ic_image t_grey_f32(const float *p, int w, int h, ptrdiff_t stride)
{
    ic_image im = {(void *)p, w, h, stride, IC_F32, IC_GREY};
    return im;
}
static inline ic_box t_box(const int b[4])
{
    ic_box r = {b[0], b[1], b[2], b[3]};
    return r;
}
/* sharp_measure over the old argument list: image pointer, size, stride, box array */
static inline ic_status t_measure_u8(const uint8_t *p, int w, int h, ptrdiff_t stride, const int box[4], float iso,
                                     sharp_features *out)
{
    ic_image im = t_grey_u8(p, w, h, stride);
    ic_box b = box ? t_box(box) : ic_box{0, 0, 0, 0};
    return sharp_measure(&im, box ? &b : nullptr, iso, out);
}
static inline ic_status t_measure_f32(const float *p, int w, int h, ptrdiff_t stride, const int box[4], float iso,
                                      sharp_features *out)
{
    ic_image im = t_grey_f32(p, w, h, stride);
    ic_box b = box ? t_box(box) : ic_box{0, 0, 0, 0};
    return sharp_measure(&im, box ? &b : nullptr, iso, out);
}
/* sharp_measure_debug over the old argument list */
static inline ic_status t_debug_u8(const uint8_t *p, int w, int h, ptrdiff_t stride, const int box[4], float iso,
                                   sharp_features *out, sharp_debug *dbg)
{
    ic_image im = t_grey_u8(p, w, h, stride);
    ic_box b = box ? t_box(box) : ic_box{0, 0, 0, 0};
    return sharp_measure_debug(&im, box ? &b : nullptr, iso, out, dbg);
}
static inline ic_status t_debug_f32(const float *p, int w, int h, ptrdiff_t stride, const int box[4], float iso,
                                    sharp_features *out, sharp_debug *dbg)
{
    ic_image im = t_grey_f32(p, w, h, stride);
    ic_box b = box ? t_box(box) : ic_box{0, 0, 0, 0};
    return sharp_measure_debug(&im, box ? &b : nullptr, iso, out, dbg);
}
/* sharp_measure_jpeg over the old argument list */
static inline ic_status t_measure_jpeg(const void *jpeg, size_t size, const int box[4], float iso, sharp_features *out)
{
    ic_box b = box ? t_box(box) : ic_box{0, 0, 0, 0};
    return sharp_measure_jpeg(jpeg, size, box ? &b : nullptr, iso, out);
}
/* sharp_jpeg_luma over the old argument list: region corners, output pointer and its stride in bytes; the output
 * image is sized to the region (at least 1 x 1 so that an empty region reaches the export's own check) */
static inline ic_status t_jpeg_luma(const void *jpeg, size_t size, int x0, int y0, int x1, int y1, uint8_t *out,
                                    ptrdiff_t stride)
{
    ic_image im = t_grey_u8(out, x1 > x0 ? x1 - x0 : 1, y1 > y0 ? y1 - y0 : 1, stride);
    const int b[4] = {x0, y0, x1, y1};
    ic_box r = t_box(b);
    return sharp_jpeg_luma(jpeg, size, &r, &im);
}

/* an interleaved 8-bit RGB image over caller memory (stride in bytes) */
static inline ic_image t_rgb(const uint8_t *p, int w, int h, ptrdiff_t stride)
{
    ic_image im = {(void *)p, w, h, stride, IC_U8, IC_RGB8};
    return im;
}
/* the subject finders over the old argument list */
static inline ic_status t_subject_rgb(const uint8_t *rgb, int w, int h, ptrdiff_t stride, const int box[4],
                                      sharp_subject *out, uint8_t *mask)
{
    ic_image im = t_rgb(rgb, w, h, stride);
    ic_box b = box ? t_box(box) : ic_box{0, 0, 0, 0};
    return sharp_subject_rgb(&im, box ? &b : nullptr, out, mask);
}
static inline ic_status t_subject_rgb_seeded(const uint8_t *rgb, int w, int h, ptrdiff_t stride, const int box[4],
                                             const uint8_t *seed, sharp_subject *out, uint8_t *mask)
{
    ic_image im = t_rgb(rgb, w, h, stride);
    ic_box b = box ? t_box(box) : ic_box{0, 0, 0, 0};
    return sharp_subject_rgb_seeded(&im, box ? &b : nullptr, seed, out, mask);
}
static inline ic_status t_subject_rgb_hybrid(const uint8_t *rgb, int w, int h, ptrdiff_t stride, const int box[4],
                                             const uint8_t *seed, const uint8_t *cam, sharp_subject *out, uint8_t *mask,
                                             int *how)
{
    ic_image im = t_rgb(rgb, w, h, stride);
    ic_box b = box ? t_box(box) : ic_box{0, 0, 0, 0};
    return sharp_subject_rgb_hybrid(&im, box ? &b : nullptr, seed, cam, out, mask, how);
}

/* the mask calls over the old argument list */
static inline ic_status t_measure_mask_u8(const uint8_t *g, int w, int h, ptrdiff_t stride, const uint8_t *mask,
                                          float iso, sharp_subject_features *out)
{
    ic_image im = t_grey_u8(g, w, h, stride);
    return sharp_measure_mask(&im, mask, iso, out);
}
static inline ic_status t_measure_mask_debug_u8(const uint8_t *g, int w, int h, ptrdiff_t stride, const uint8_t *mask,
                                                float iso, sharp_subject_features *out, sharp_debug *dbg)
{
    ic_image im = t_grey_u8(g, w, h, stride);
    return sharp_mask_debug(&im, mask, iso, out, dbg);
}
static inline ic_status t_measure_mask_ex_u8(const uint8_t *g, int w, int h, ptrdiff_t stride, const uint8_t *mask,
                                             const uint8_t *exclude, float iso, int flags, sharp_subject_features *out,
                                             sharp_subject_features_ex *ex, sharp_mask_tile *tiles, int tiles_cap,
                                             sharp_debug *dbg)
{
    ic_image im = t_grey_u8(g, w, h, stride);
    return sharp_mask_ex(&im, mask, exclude, iso, flags, out, ex, tiles, tiles_cap, dbg);
}

/* the RAW feature calls over the old argument lists (a status; a(ISO) as a double). The library has no built-in noise
 * table: a call with noise == nullptr here uses this test table (an arbitrary rising curve), so the tests need no table
 * of their own. */
static const double t_tab_iso[] = {400, 500, 800, 1600, 2000, 2500, 3200, 4000, 5000, 6400, 8000, 10000, 12800};
static const double t_tab_a[] = {1.875,  1.494,  4.877,  6.997,  9.065,  18.519, 14.485,
                                 18.962, 17.774, 14.505, 22.187, 45.036, 49.043};
static const sharp_raw_noise t_test_table = {13, t_tab_iso, t_tab_a};
static inline double t_raw_noise_a(double iso, const sharp_raw_noise *table)
{
    double v = 0;
    sharp_raw_noise_a(iso, table ? table : &t_test_table, &v);
    return v;
}
static inline ic_image t_cfa_u16(const uint16_t *p, int w, int h, ptrdiff_t stride)
{
    ic_image im = {(void *)p, w, h, stride, IC_U16, IC_CFA_RGGB};
    return im;
}
static inline ic_status t_raw_ob_variance(const uint16_t *ob, int w, int h, ptrdiff_t stride, int cfa, double var[4])
{
    ic_image im = t_cfa_u16(ob, w, h, stride);
    return sharp_raw_ob_variance(ob ? &im : nullptr, cfa, var);
}
static inline ic_status t_raw_lum_features(const uint16_t *win, int w, int h, ptrdiff_t stride, int cfa,
                                           const double black[4], const double ob_var[4], double iso,
                                           const sharp_raw_noise *noise, int threads, sharp_rawfeat *out)
{
    ic_image im = t_cfa_u16(win, w, h, stride);
    return sharp_raw_lum_features(win ? &im : nullptr, cfa, black, ob_var, iso, noise ? noise : &t_test_table, threads,
                                  out);
}

/* sharp_raw_denoise_grey over the old argument list */
static inline ic_status t_raw_denoise_grey(const uint16_t *win, int w, int h, ptrdiff_t stride, int cfa,
                                           const double black[4], const double gain[4], const double ob_var[4],
                                           double iso, const sharp_raw_noise *noise, const sharp_dn_params *par,
                                           int threads, float *out, ptrdiff_t out_stride, sharp_dn_info *info)
{
    ic_image wi = t_cfa_u16(win, w, h, stride);
    ic_image oi = {out, w, h, out_stride, IC_F32, IC_GREY};
    return sharp_raw_denoise_grey(win ? &wi : nullptr, cfa, black, gain, ob_var, iso, noise ? noise : &t_test_table,
                                  par, threads, out ? &oi : nullptr, info);
}

/* the tracker calls over the old argument lists (the peak count or a status) */
static inline ic_status t_track_match(const uint8_t *img, int w, int h, ptrdiff_t stride, const uint8_t *tmpl, int tw,
                                      int th, ptrdiff_t tstride, const uint8_t *weight, ptrdiff_t wstride, float cx,
                                      float cy, float rx, float ry, const float *scales, int nscales, float *out8)
{
    ic_image a = t_grey_u8(img, w, h, stride), t = t_grey_u8(tmpl, tw, th, tstride),
             k = t_grey_u8(weight, tw, th, wstride);
    return sharp_track_match(img ? &a : nullptr, tmpl ? &t : nullptr, weight ? &k : nullptr, cx, cy, rx, ry, scales,
                             nscales, out8);
}
static inline int t_track_peaks(const uint8_t *img, int w, int h, ptrdiff_t stride, const uint8_t *tmpl, int tw, int th,
                                ptrdiff_t tstride, const uint8_t *weight, ptrdiff_t wstride, float cx, float cy,
                                float rx, float ry, const float *scales, int nscales, int k, float *peaks)
{
    ic_image a = t_grey_u8(img, w, h, stride), t = t_grey_u8(tmpl, tw, th, tstride),
             kw = t_grey_u8(weight, tw, th, wstride);
    int32_t n = 0;
    ic_status rc = sharp_track_peaks(img ? &a : nullptr, tmpl ? &t : nullptr, weight ? &kw : nullptr, cx, cy, rx, ry,
                                     scales, nscales, k, peaks, &n);
    return rc == IC_OK ? (int)n : (int)rc;
}

/* the motion call over the old argument list (one stride for both frames) */
static inline ic_status t_motion_mh(const uint8_t *a, const uint8_t *b, int w, int h, ptrdiff_t stride,
                                    const sharp_mh_params *params, float *vx, float *vy, float *ncc, int8_t *hyp,
                                    sharp_mh_info *info)
{
    ic_image ia = t_grey_u8(a, w, h, stride), ib = t_grey_u8(b, w, h, stride);
    return sharp_motion_mh(a ? &ia : nullptr, b ? &ib : nullptr, params, vx, vy, ncc, hyp, info);
}

/* the tracker's push over the old argument list */
static inline ic_status t_klt_push(sharp_klt *k, const uint8_t *frame, int w, int h, ptrdiff_t stride)
{
    ic_image im = t_grey_u8(frame, w, h, stride);
    return sharp_klt_push(k, frame ? &im : nullptr);
}

/* the Pan Diff calls over the old argument lists */
static inline ic_status t_pdiff_push(sharp_pdiff *d, const uint8_t *grey, int w, int h, ptrdiff_t stride,
                                     const uint8_t *cb, const uint8_t *cr, int cw, int ch, ptrdiff_t cstride)
{
    ic_image g = t_grey_u8(grey, w, h, stride), b = t_grey_u8(cb, cw, ch, cstride), r = t_grey_u8(cr, cw, ch, cstride);
    return sharp_pdiff_push(d, grey ? &g : nullptr, cb ? &b : nullptr, cr ? &r : nullptr);
}
static inline ic_status t_pdiff_map(const sharp_pdiff *d, int frame, uint8_t *out, int w, int h, ptrdiff_t stride)
{
    ic_image o = t_grey_u8(out, w, h, stride);
    return sharp_pdiff_map(d, frame, out ? &o : nullptr);
}
static inline ic_status t_pdiff_residual(const sharp_pdiff *d, int frame, float *out, int w, int h, ptrdiff_t stride)
{
    ic_image o = t_grey_f32(out, w, h, stride);
    return sharp_pdiff_residual(d, frame, out ? &o : nullptr);
}

/* the crawl step over the old argument list */
static inline ic_status t_crawl_at(const uint8_t *rgb, int w, int h, ptrdiff_t stride, const uint8_t *prior, int pw,
                                   int ph, const float box[4], float grow, float dilate, int max_side,
                                   sharp_crawl_res *out, uint8_t *mask, int mw, int mh)
{
    ic_image im = t_rgb(rgb, w, h, stride), pi = t_grey_u8(prior, pw, ph, pw), mi = t_grey_u8(mask, mw, mh, mw);
    return sharp_crawl_at(rgb ? &im : nullptr, prior ? &pi : nullptr, box, grow, dilate, max_side, out,
                          mask ? &mi : nullptr);
}

/* the defocus calls over the old argument lists */
static inline ic_status t_defocus_map_u8(const uint8_t *gray, int w, int h, ptrdiff_t stride,
                                         const sharp_defocus_params *par, float *sigma, float *conf, float *sparse,
                                         sharp_defocus_info *info)
{
    ic_image im = t_grey_u8(gray, w, h, stride);
    return sharp_defocus_map(gray ? &im : nullptr, par, sigma, conf, sparse, info);
}
static inline ic_status t_subject_dfx_rgb(const uint8_t *rgb, int w, int h, ptrdiff_t stride, const int box[4],
                                          const uint8_t *seed, const sharp_defocus_cue *cue, sharp_subject *out,
                                          uint8_t *mask, int *how)
{
    ic_image im = t_rgb(rgb, w, h, stride);
    ic_box b = box ? t_box(box) : ic_box{0, 0, 0, 0};
    return sharp_subject_dfx_rgb(rgb ? &im : nullptr, box ? &b : nullptr, seed, cue, out, mask, how);
}
static inline ic_status t_crawl_at_dfx(const uint8_t *rgb, int w, int h, ptrdiff_t stride, const uint8_t *prior, int pw,
                                       int ph, const float box[4], float grow, float dilate, int max_side,
                                       const sharp_defocus_cue *cue, sharp_crawl_res *out, uint8_t *mask, int mw,
                                       int mh)
{
    ic_image im = t_rgb(rgb, w, h, stride), pi = t_grey_u8(prior, pw, ph, pw), mi = t_grey_u8(mask, mw, mh, mw);
    return sharp_crawl_at_dfx(rgb ? &im : nullptr, prior ? &pi : nullptr, box, grow, dilate, max_side, cue, out,
                              mask ? &mi : nullptr);
}

#endif
