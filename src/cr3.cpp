/* SPDX-License-Identifier: GPL-3.0-or-later */
/* CR3 (ISO-BMFF) container: finds the embedded full-size JPEG. */
#define SHARP_BUILD 1
#include "sharp.h"
#include "api_util.h"
#include "internal.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace sharp {

/* ------------------------------------------------------------------ CR3 (ISO-BMFF) */

static uint32_t be32(const uint8_t *p)
{ return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }
static uint64_t be64(const uint8_t *p) { return ((uint64_t)be32(p) << 32) | be32(p + 4); }

struct Box {
    uint64_t start, end;
};   /* payload range */

/* The header before mdat is < 1 MB on every CR3 body seen; a box walk that reaches past this is a damaged
 * file, not a reason to allocate gigabytes. The full-size JPEG is < 64 MB on every body. A CR3 has fewer
 * than 20 boxes on any level; CR3_MAX_BOXES bounds each walk on a crafted file. */
static const uint64_t CR3_MAX_HEAD = 64ull << 20, CR3_MAX_JPEG = 256ull << 20;
static const int CR3_MAX_BOXES = 4096;

/* The ISO-BMFF box header at h[a], for a box that must end by `limit` (the end of the enclosing box, or of the
 * file at the top level). Size field 0: the box runs to limit; 1: a 64-bit largesize follows the type. Returns
 * false when the header does not fit in the buffer or before limit, or when the size is smaller than the
 * header or reaches past limit (so a + size never wraps and every step of a walk advances by >= 8 bytes). */
static bool box_header(const std::vector<uint8_t> &h, uint64_t a, uint64_t limit, uint64_t &size, uint64_t &hl)
{
    const uint64_t n = std::min<uint64_t>(limit, h.size());
    if (a > n || n - a < 8) return false;
    size = be32(&h[a]);
    hl = 8;
    if (size == 1) {
        if (n - a < 16) return false;
        size = be64(&h[a + 8]);
        hl = 16;
    } else if (size == 0) {
        size = limit - a;
    }
    return size >= hl && size <= limit - a;
}

/* the first child box `name` of the payload [a, b) (b <= h.size()); false when absent or a box is damaged */
static bool find_child(const std::vector<uint8_t> &h, uint64_t a, uint64_t b, const char *name, Box &out)
{
    for (int k = 0; k < CR3_MAX_BOXES && a < b; k++) {
        uint64_t size, hl;
        if (!box_header(h, a, b, size, hl)) return false;
        if (!memcmp(&h[a + 4], name, 4)) {
            out.start = a + hl;
            out.end = a + size;
            return true;
        }
        a += size;
    }
    return false;
}

static bool contains(const std::vector<uint8_t> &h, const Box &b, const char *tag)
{
    for (uint64_t i = b.start; i + 4 <= b.end; i++)
        if (!memcmp(&h[i], tag, 4)) return true;
    return false;
}

/* size of the open file (UINT64_MAX when unknown); leaves the position at the start */
static uint64_t file_size(FILE *fp)
{
#if defined(_WIN32)
    const long long n = _fseeki64(fp, 0, SEEK_END) == 0 ? _ftelli64(fp) : -1;
#else
    const long long n = fseeko(fp, 0, SEEK_END) == 0 ? (long long)ftello(fp) : -1;
#endif
    rewind(fp);
    return n < 0 ? UINT64_MAX : (uint64_t)n;
}

int cr3_locate(FILE *fp, uint64_t *off, uint64_t *sz)
{
    const uint64_t fsize = file_size(fp);
    std::vector<uint8_t> h(512 * 1024);
    size_t got = fread(h.data(), 1, h.size(), fp);
    h.resize(got);
    /* top-level walk up to mdat. Every box before mdat must lie inside the file; mdat may reach past its end
     * (a truncated copy whose JPEG, at the start of mdat, is still complete). */
    uint64_t pos = 0, moov_at = 0, moov_hl = 0, moov_size = 0;
    bool have_moov = false, have_mdat = false;
    for (int k = 0; k < CR3_MAX_BOXES && pos <= CR3_MAX_HEAD; k++) {
        if (pos + 16 > h.size()) {
            size_t old = h.size();
            h.resize(pos + 64 * 1024);
            size_t more = fread(h.data() + old, 1, h.size() - old, fp);
            h.resize(old + more);
        }
        const bool mdat = pos + 8 <= h.size() && !memcmp(&h[pos + 4], "mdat", 4);
        uint64_t size, hl;
        if (!box_header(h, pos, mdat ? UINT64_MAX : fsize, size, hl)) break;
        if (mdat) {
            have_mdat = true;
            break;
        }
        if (!memcmp(&h[pos + 4], "moov", 4)) {
            moov_at = pos;
            moov_hl = hl;
            moov_size = size;
            have_moov = true;
        }
        pos += size;
    }
    if (!have_moov || !have_mdat) return SHARP_E_FORMAT;
    /* the walk read past moov, so h holds all of it unless the walk stopped early */
    if (moov_at + moov_size > h.size()) return SHARP_E_FORMAT;
    const Box moov{moov_at + moov_hl, moov_at + moov_size};
    Box trak, mdia, minf, stbl, stsd, stsz, stco;
    if (!find_child(h, moov.start, moov.end, "trak", trak)) return SHARP_E_FORMAT;
    if (!find_child(h, trak.start, trak.end, "mdia", mdia)) return SHARP_E_FORMAT;
    if (!find_child(h, mdia.start, mdia.end, "minf", minf)) return SHARP_E_FORMAT;
    if (!find_child(h, minf.start, minf.end, "stbl", stbl)) return SHARP_E_FORMAT;
    /* the sample entry of the first track: 'CRAW' with a 'JPEG' child, or with 'hvcC' in an HDR PQ CR3 */
    if (!find_child(h, stbl.start, stbl.end, "stsd", stsd)) return SHARP_E_FORMAT;
    if (contains(h, stsd, "hvcC") || contains(h, stsd, "HEVC")) return SHARP_E_HEVC;
    if (!find_child(h, stbl.start, stbl.end, "stsz", stsz)) return SHARP_E_FORMAT;
    /* stsz: version/flags (4), sample_size (4), count (4), [sizes] */
    if (stsz.start + 12 > stsz.end) return SHARP_E_FORMAT;
    uint64_t sample = be32(&h[stsz.start + 4]);
    if (sample == 0) {
        if (stsz.start + 16 > stsz.end) return SHARP_E_FORMAT;
        sample = be32(&h[stsz.start + 12]);
    }
    uint64_t offset;
    if (find_child(h, stbl.start, stbl.end, "co64", stco)) {
        if (stco.start + 16 > stco.end) return SHARP_E_FORMAT;
        offset = be64(&h[stco.start + 8]);
    } else if (find_child(h, stbl.start, stbl.end, "stco", stco)) {
        if (stco.start + 12 > stco.end) return SHARP_E_FORMAT;
        offset = be32(&h[stco.start + 8]);
    } else return SHARP_E_FORMAT;
    if (sample < 4 || sample > CR3_MAX_JPEG) return SHARP_E_FORMAT;
    *off = offset;
    *sz = sample;
    return SHARP_OK;
}


int cr3_read_jpeg(const char *path, std::vector<uint8_t> &jpg, uint64_t *off_out, uint64_t *sz_out)
{
    FileCloser file(fopen(path, "rb"));
    FILE *fp = file.f;
    if (!fp) return SHARP_E_IO;
    uint64_t off, sz;
    int rc = cr3_locate(fp, &off, &sz);
    if (rc == SHARP_OK) {
        if (off_out) *off_out = off;
        if (sz_out) *sz_out = sz;
#if defined(_WIN32)
        if (_fseeki64(fp, (long long)off, SEEK_SET) != 0) rc = SHARP_E_IO;
#else
        if (fseeko(fp, (off_t)off, SEEK_SET) != 0) rc = SHARP_E_IO;
#endif
        if (rc == SHARP_OK) {
            jpg.resize((size_t)sz);
            if (fread(jpg.data(), 1, (size_t)sz, fp) != (size_t)sz) rc = SHARP_E_IO;
            else if (jpg[0] != 0xff || jpg[1] != 0xd8) rc = SHARP_E_FORMAT;
        }
    }
    return rc;
}
} // namespace sharp
