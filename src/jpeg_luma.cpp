/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Fast luma-only crop decoder for baseline JPEGs (the embedded full-size JPEG of Canon CR3 files).
 *
 * Why: libjpeg-turbo's cropped decode of the R5 II embedded JPEG (8192 x 5464, 4:2:2, no restart
 * markers) costs most of the per-frame time, almost all of it Huffman decoding, because without
 * restart markers every symbol up to the crop's last block row has to be parsed. The crop is ~10 %
 * of the image width, so ~90 % of the parsed symbols are never used. This decoder parses the same
 * symbols with less work per symbol, and parses the rows above the crop in several chains at once:
 *   - the entropy-coded data is unstuffed (0xFF 0x00 -> 0xFF) chunk by chunk into a clean buffer,
 *     so the bit reader refills branch-free (64-bit loads) instead of checking every byte;
 *   - symbols that are not needed (rows above the crop, chroma, luma outside the crop's columns)
 *     are only parsed: one table lookup gives the code length plus extra bits and the coefficient
 *     advance of a group of symbols (as many as fit in the lookahead); only the luma DC predictor
 *     is kept;
 *   - the rows above the crop go through a branch-free state machine run as 3 independent chains
 *     started at different offsets, which resynchronise with the true parse (see skip_prefix);
 *   - luma blocks inside the crop are decoded, dequantised and inverse transformed with libjpeg's
 *     integer "islow" IDCT, the default of turbojpeg, so the pixels are identical to the turbojpeg
 *     path; they go straight into the float crop the measurement reads;
 *   - decoding stops after the crop's last block row.
 *
 * Supported: baseline / extended sequential Huffman, 8-bit, one scan with all components
 * interleaved (or a single-component image), any sampling factors with luma at the maximum,
 * restart intervals (parsed serially). Anything else (progressive, arithmetic, 12-bit, multi-scan,
 * CMYK, Adobe RGB) returns a negative code and the caller falls back to turbojpeg.
 * Environment (for comparisons): SHARP_JPEG=turbo in sharp.cpp, SHARP_JPEG_SERIAL=1,
 * SHARP_JPEG_CHAINS=1..4.
 */
#include "internal.h"
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>

namespace sharp {

namespace {

const int LB = 11;   /* Huffman lookahead bits */
const int LMASK = (1 << LB) - 1;

static const uint8_t ZZ[64 + 16] = {   /* zigzag index -> natural (row-major) index; tail guards overrun */
                                    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33,
                                    40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36,
                                    29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54,
                                    47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63};

static inline int extend(int v, int s) { return v < (1 << (s - 1)) ? v - (1 << s) + 1 : v; }

/* One Huffman table with its lookahead tables (all indexed by the next LB bits). */
struct Huff {
    bool present = false, ac = false;
    uint16_t look[1 << LB];   /* (code length << 8) | symbol; 0 = code longer than LB */
    /* AC parse, a group of symbols: len1 [0,5) adv1 [5,12) len_all [12,17) adv_all [17,24)
     * adv_before_last [24,31); single symbol: len_all = len1, adv_all = adv1, before_last = 0;
     * adv = run + 1, 16 for ZRL, 64 for EOB. DC parse: len + extra bits in [0,5). 0 = slow path. */
    uint32_t skip[1 << LB];
    /* AC decode: value << 16 | ZRL 0x2000 | EOB 0x1000 | run << 8 | total length;
     * DC decode: diff << 8 | total length. 0 = slow path */
    int32_t fast[1 << LB];
    int32_t maxcode[18];
    int32_t valoff[17];
    uint8_t vals[256];
    bool build(const uint8_t *bits, const uint8_t *hv, int nv, bool is_ac)
    {
        ac = is_ac;
        memset(look, 0, sizeof look);
        memset(skip, 0, sizeof skip);
        memset(fast, 0, sizeof fast);
        memcpy(vals, hv, (size_t)nv);
        uint32_t code = 0;
        int k = 0;
        for (int l = 1; l <= 16; l++) {
            valoff[l] = k - (int)code;
            for (int i = 0; i < bits[l - 1]; i++, k++, code++) {
                if (k >= nv) return false;
                if (l > LB) continue;
                const int lo = (int)(code << (LB - l)), hi = (int)((code + 1) << (LB - l)), sym = hv[k];
                const int s = sym & 15, run = sym >> 4;
                for (int j = lo; j < hi; j++) {
                    look[j] = (uint16_t)((l << 8) | sym);
                    if (!ac) {
                        skip[j] = (uint32_t)(l + s);
                        if (s == 0) fast[j] = l;
                        else if (l + s <= LB) {
                            const int v = extend((j >> (LB - l - s)) & ((1 << s) - 1), s);
                            fast[j] = (int32_t)(((uint32_t)v << 8) | (uint32_t)(l + s));
                        }
                        continue;
                    }
                    const int adv = s == 0 ? (run == 15 ? 16 : 64) : run + 1;
                    skip[j] = (uint32_t)((adv << 5) | (l + s));
                    if (s == 0) fast[j] = (int32_t)((run == 15 ? 0x2000 : 0x1000) | l);
                    else if (l + s <= LB) {
                        const int v = extend((j >> (LB - l - s)) & ((1 << s) - 1), s);
                        fast[j] = (int32_t)(((uint32_t)v << 16) | (uint32_t)(run << 8) | (uint32_t)(l + s));
                    }
                }
            }
            maxcode[l] = bits[l - 1] ? (int)code - 1 : -1;
            if (code > (1u << l)) return false;
            code <<= 1;
        }
        maxcode[17] = 0x7fffffff;
        if (ac) {
            /* group as many symbols as fit in the lookahead; usable while the symbols before the last
             * do not end the block (k + prefix < 64) */
            static thread_local uint32_t one[1 << LB];
            memcpy(one, skip, sizeof one);
            for (int j = 0; j <= LMASK; j++) {
                const uint32_t e = one[j];
                const int l1 = e & 31, a1 = (e >> 5) & 127;
                if (!e) continue;
                skip[j] = e | ((uint32_t)l1 << 12) | ((uint32_t)a1 << 17);
                if (a1 >= 64 || l1 >= LB) continue;
                int len = l1, adv = a1, pre = 0, last = a1;
                for (;;) {
                    if (last >= 64 || adv >= 63 || len >= LB) break;
                    const uint32_t e2 = one[(j << len) & LMASK];
                    const int l2 = e2 & 31, a2 = (e2 >> 5) & 127;
                    if (!e2 || len + l2 > LB) break;
                    pre = adv;
                    len += l2;
                    adv += a2;
                    last = a2;
                }
                if (len == l1) continue;
                skip[j] = e | ((uint32_t)len << 12) | ((uint32_t)adv << 17) | ((uint32_t)pre << 24);
            }
        }
        present = true;
        return true;
    }
};

/* Entropy-coded data unstuffed into a clean buffer, chunk by chunk as the decoder advances.
 * RST markers are dropped and their positions (in clean bytes) recorded; any other marker ends
 * the data. The buffer always has 64 zero bytes past the end (zeros like libjpeg on truncation). */
/* zero padding after the clean data: more than one MCU of the worst case (4 blocks x 64 symbols x
 * 27 bits) and than one parse chunk, so checking the position once per MCU / chunk is enough */
const size_t PAD = 2048;

struct Clean {
    std::vector<uint8_t> buf;
    std::vector<size_t> rst;   /* clean offsets where a restart interval begins */
    const uint8_t *src = nullptr, *send = nullptr;
    size_t len = 0;
    bool done = false;
    void init(const uint8_t *s, const uint8_t *e)
    {
        src = s;
        send = e;
        len = 0;
        done = false;
        rst.clear();
        if (buf.size() < (size_t)(e - s) + PAD + 64) buf.resize((size_t)(e - s) + PAD + 64);
        memset(buf.data(), 0, PAD);
    }
    /* clean at least up to `need` bytes (or to the end) */
    void ensure(size_t need)
    {
        while (!done && len < need) {
            const uint8_t *lim = std::min(send, src + 65536);
            while (src < lim) {
                const uint8_t *q = (const uint8_t *)memchr(src, 0xFF, (size_t)(lim - src));
                const uint8_t *stop = q ? q : lim;
                memcpy(buf.data() + len, src, (size_t)(stop - src));
                len += (size_t)(stop - src);
                src = stop;
                if (!q) break;
                if (q + 1 >= send) {
                    src = send;
                    break;
                }
                const uint8_t m = q[1];
                if (m == 0x00) {
                    buf[len++] = 0xFF;
                    src = q + 2;
                } else if (m == 0xFF) {
                    src = q + 1;
                }            /* fill byte */
                else if (m >= 0xD0 && m <= 0xD7) {
                    rst.push_back(len);
                    src = q + 2;
                } else {
                    src = send;
                    break;
                }                     /* EOI or another marker: end of data */
            }
            if (src >= send) done = true;
            memset(buf.data() + len, 0, PAD);   /* a corrupt stream parses zeros, never past the buffer */
        }
    }
};

/* compiler portability: GCC / Clang builtins, MSVC intrinsics */
#if defined(__GNUC__)
#define SJ_INLINE inline __attribute__((always_inline))
#define SJ_COLD __attribute__((noinline, cold))
#define SJ_LIKELY(x) __builtin_expect(!!(x), 1)
#define SJ_BSWAP64(x) __builtin_bswap64(x)
#define SJ_PRAGMA(x) _Pragma(#x)
#define SJ_UNROLL(n) SJ_PRAGMA(GCC unroll n)
#elif defined(_MSC_VER)
#include <stdlib.h>
#define SJ_INLINE __forceinline
#define SJ_COLD __declspec(noinline)
#define SJ_LIKELY(x) (x)
#define SJ_BSWAP64(x) _byteswap_uint64(x)
#define SJ_UNROLL(n)
#else
#define SJ_INLINE inline
#define SJ_COLD
#define SJ_LIKELY(x) (x)
static inline uint64_t SJ_BSWAP64(uint64_t v)
{
    v = ((v & 0x00ff00ff00ff00ffull) << 8) | ((v >> 8) & 0x00ff00ff00ff00ffull);
    v = ((v & 0x0000ffff0000ffffull) << 16) | ((v >> 16) & 0x0000ffff0000ffffull);
    return (v << 32) | (v >> 32);
}
#define SJ_UNROLL(n)
#endif

struct Reader {
    const uint8_t *p;
    uint64_t buf = 0;   /* left aligned; the bits past n are the true next bits (branch-free refill) */
    int n = 0;          /* valid bits */
    inline void refill()   /* afterwards 56 <= n <= 63 */
    {
        uint64_t v;
        memcpy(&v, p, 8);
        buf |= SJ_BSWAP64(v) >> n;
        p += (63 - n) >> 3;
        n |= 56;
    }
    inline void need(int k)
    {
        if (n < k) refill();
    }
    inline uint32_t peek() const { return (uint32_t)(buf >> (64 - LB)); }
    inline void drop(int k)
    {
        buf <<= k;
        n -= k;
    }
    inline int get(int s)
    {
        const int v = (int)(buf >> (64 - s));
        drop(s);
        return v;
    }
};

/* symbol of a code longer than LB bits: (code length << 8) | symbol, from the left-aligned bit buffer.
 * Out of line and by value, so the reader state of the hot loops stays in registers. */
static SJ_COLD int slow_code(uint64_t buf, const Huff &h)
{
    for (int l = LB + 1; l <= 16; l++) {
        const int32_t c = (int32_t)(buf >> (64 - l));
        if (c <= h.maxcode[l]) return (l << 8) | h.vals[(c + h.valoff[l]) & 0xff];
    }
    return 16 << 8;   /* corrupt data */
}

static SJ_INLINE int slow_sym(Reader &r, const Huff &h)
{
    const int v = slow_code(r.buf, h);
    r.drop(v >> 8);
    return v & 0xff;
}

static SJ_INLINE int dc_diff(Reader &r, const Huff &h)
{
    r.need(32);
    const int32_t f = h.fast[r.peek()];
    if (f) {
        r.drop(f & 31);
        return f >> 8;
    }
    const uint16_t e = h.look[r.peek()];
    int s;
    if (e) {
        r.drop(e >> 8);
        s = e & 15;
    } else s = slow_sym(r, h) & 15;
    return s ? extend(r.get(s), s) : 0;
}

/* one skip-table step of the AC coefficients (<= 26 bits, no refill) */
static SJ_INLINE void skip_step(Reader &r, const Huff &h, int &k)
{
    const uint32_t e = h.skip[r.peek()];
    if (SJ_LIKELY(e != 0)) {
        /* the whole group or only its first symbol, chosen without a branch (data dependent) */
        const uint32_t all = (uint32_t)(k + (int)(e >> 24) < 64);
        const uint32_t m = 0u - all;
        const int len = (int)((((e >> 12) & 31) & m) | ((e & 31) & ~m));
        const int adv = (int)((((e >> 17) & 127) & m) | (((e >> 5) & 127) & ~m));
        r.drop(len);
        k += adv;
    } else {
        const int sym = slow_sym(r, h), s = sym & 15, run = sym >> 4;
        r.drop(s);
        k += s ? run + 1 : (run == 15 ? 16 : 64);
    }
}

/* AC coefficients from zigzag index k on; a refill covers two steps (2 x 26 <= 56 bits) */
static SJ_INLINE void skip_ac(Reader &r, const Huff &h, int k = 1)
{
    for (;;) {
        r.refill();
        skip_step(r, h, k);
        if (k >= 64) break;
        skip_step(r, h, k);
        if (k >= 64) break;
    }
}

/* a whole skipped luma block; returns the DC difference */
static SJ_INLINE int skip_yblock(Reader &r, const Huff &hd, const Huff &ha)
{
    r.refill();
    int d;
    const int32_t f = hd.fast[r.peek()];
    if (SJ_LIKELY(f != 0)) {
        r.drop(f & 31);
        d = f >> 8;
    } else {
        const uint16_t e = hd.look[r.peek()];
        int s;
        if (e) {
            r.drop(e >> 8);
            s = e & 15;
        } else s = slow_sym(r, hd) & 15;
        d = s ? extend(r.get(s), s) : 0;
    }
    int k = 1;
    skip_step(r, ha, k);
    if (k < 64) skip_ac(r, ha, k);
    return d;
}

/* a whole chroma block: DC (<= 27 bits) and the first AC step (<= 26 bits) share one refill */
static SJ_INLINE void skip_block(Reader &r, const Huff &hd, const Huff &ha)
{
    r.refill();
    const uint32_t e = hd.skip[r.peek()];
    if (SJ_LIKELY(e != 0)) r.drop((int)e);
    else {
        const int s = slow_sym(r, hd) & 15;
        r.drop(s);
    }
    int k = 1;
    skip_step(r, ha, k);
    if (k < 64) skip_ac(r, ha, k);
}

/* Branch-free parse state machine for runs of skipped MCUs. A chain's whole state is three integers:
 * the bit position, kb = (blocks done << 7) | k (k = next zigzag index of the current block) and the
 * luma DC predictor, so two chains stay in registers. The block position in the MCU (blocks done mod
 * nb; nb a power of two) selects the table pair (DC and AC table), k == 0 selects DC or AC, and the
 * concatenated lookahead tables make a step: load, shift, table load, select, add - no data-dependent
 * branch except the rare long code (a mispredicted branch would flush the other chain's work too). */
struct Uni {
    /* per state (pair << 1 | ac), indexed by the lookahead: len [0,5) adv [5,12) adv_before_last
     * [12,19) luma DC difference [20,32) (signed; pair-0 DC entries only). A group entry is usable
     * while k + adv_before_last < 64; adv_before_last = 127 marks "resolve one symbol the slow way"
     * (long code, luma DC extra bits past the lookahead, missing entry). */
    uint32_t e[6 << LB];
    uint32_t so[128 * 8];     /* (kb & (128 nb - 1)) -> state << LB */
    const Huff *h[6];
    int nb = 0;
    bool ok = false;
};

struct Chain {
    int64_t bp = 0;
    int32_t kb = 0, pred = 0;
};

static SJ_INLINE uint64_t bits_at(const uint8_t *base, int64_t bp)
{
    uint64_t v;
    memcpy(&v, base + (bp >> 3), 8);
    return SJ_BSWAP64(v) << (bp & 7);   /* >= 57 valid bits, left aligned */
}


static SJ_INLINE void seek(Reader &r, const uint8_t *base, int64_t b)
{
    r.p = base + (b >> 3);
    r.buf = 0;
    r.n = 0;
    r.refill();
    r.drop((int)(b & 7));
}

static SJ_COLD uint32_t uni_slow(uint64_t buf, const Huff &h, int st, int *d)
{
    /* (len << 8) | adv for a code the table does not resolve (long code, or a luma DC whose extra
     * bits do not fit in the lookahead) */
    const uint32_t lk = h.look[buf >> (64 - LB)];
    int l, sym;
    if (lk) {
        l = lk >> 8;
        sym = lk & 0xff;
    } else {
        const int v = slow_code(buf, h);
        l = v >> 8;
        sym = v & 0xff;
    }
    const int s = sym & 15;
    if (!(st & 1)) {
        *d = (st == 0 && s) ? extend((int)((buf << l) >> (64 - s)), s) : 0;
        return (uint32_t)((l + s) << 8) | 1u;
    }
    const int run = sym >> 4;
    *d = 0;
    return (uint32_t)((l + s) << 8) | (uint32_t)(s ? run + 1 : (run == 15 ? 16 : 64));
}

/* one step: a group of symbols that never crosses a block end */
static SJ_INLINE void ustep(Chain &c, const Uni &U, const uint8_t *base, int32_t kmask)
{
    const uint64_t buf = bits_at(base, c.bp);
    const uint32_t so = U.so[c.kb & kmask];
    const uint32_t e = U.e[so | (uint32_t)(buf >> (64 - LB))];
    const int k = c.kb & 127;
    int len, adv, d;
    if (SJ_LIKELY(k + (int)((e >> 12) & 127) < 64)) {
        len = (int)(e & 31);
        adv = (int)((e >> 5) & 127);
        d = (int32_t)e >> 20;
    } else {
        const int st = (int)(so >> LB);
        const uint32_t v = uni_slow(buf, *U.h[st], st, &d);
        len = (int)(v >> 8);
        adv = (int)(v & 255);
    }
    c.bp += len;
    c.pred += d;
    const int32_t t = c.kb + adv;                 /* k stays below 128 */
    const int32_t u = (t + 64) & ~127;            /* block done (k >= 64): next block, k = 0 */
    c.kb = (t & 64) ? u : t;
}

/* CH steps of each of N chains, the chain states held in registers */
template <int N, int CH> static SJ_INLINE void uchunk(Chain *c, const Uni &U, const uint8_t *base)
{
    const int32_t kmask = 128 * U.nb - 1;
    Chain x[N];
    for (int i = 0; i < N; i++) x[i] = c[i];
    SJ_UNROLL(16)
    for (int s = 0; s < CH; s++) {
        SJ_UNROLL(4)
        for (int i = 0; i < N; i++) ustep(x[i], U, base, kmask);
    }
    for (int i = 0; i < N; i++) c[i] = x[i];
}

/* run chain c to block `target` exactly (the chain is at a block start then) */
static bool urun(Chain &c, const Uni &U, int64_t target, Clean &cl)
{
    const uint8_t *base = cl.buf.data();
    enum { CH = 16 };   /* steps per chunk; a step completes at most one block */
    for (;;) {
        const size_t at = (size_t)(c.bp >> 3);
        if (at + 32768 > cl.len && !cl.done) cl.ensure(at + 65536);
        if (at > cl.len) return false;   /* past the data: corrupt stream */
        if (target - (c.kb >> 7) <= CH) break;
        uchunk<1, CH>(&c, U, base);
    }
    while ((c.kb >> 7) < target) ustep(c, U, base, 128 * U.nb - 1);
    return true;
}

static void uni_build(Uni &U, const int *pair_of_block, int nb, const Huff *const *dc, const Huff *const *ac,
                      int npairs)
{
    U.ok = false;
    if ((nb != 1 && nb != 2 && nb != 4 && nb != 8) || npairs > 3) return;
    U.nb = nb;
    for (int i = 0; i < 128 * nb; i++) {
        const int k = i & 127, pos = i >> 7;
        U.so[i] = (uint32_t)(pair_of_block[pos] * 2 + (k != 0)) << LB;
    }
    const uint32_t SLOW = 127u << 12;
    for (int pi = 0; pi < npairs; pi++) {
        uint32_t *ed = U.e + ((size_t)(2 * pi) << LB), *ea = U.e + ((size_t)(2 * pi + 1) << LB);
        U.h[2 * pi] = dc[pi];
        U.h[2 * pi + 1] = ac[pi];
        for (int j = 0; j <= LMASK; j++) {
            /* AC: the group fields of the skip entry */
            const uint32_t g = ac[pi]->skip[j];
            ea[j] = g ? ((g >> 12) & 31) | (((g >> 17) & 127) << 5) | (((g >> 24) & 127) << 12) : SLOW;
            if (pi == 0) {
                const int32_t f = dc[pi]->fast[j];
                ed[j] = f ? (uint32_t)(f & 31) | (1u << 5) | ((uint32_t)(f >> 8) << 20) : SLOW;
            } else {
                const uint32_t len = dc[pi]->skip[j];
                ed[j] = len ? len | (1u << 5) : SLOW;
            }
        }
    }
    U.ok = true;
}

/* ------------------------------------------------------------------ multi-chain skip of the rows above the crop
 * Without restart markers every symbol up to the crop must be parsed, and one parse is a serial chain
 * of dependent loads (latency bound). The rows above the crop are split in N parts: chain 0 starts at
 * the scan start, chain i at a guessed byte offset S_i assuming a block starts there, and all run in
 * one loop (N independent dependency chains). Huffman streams resynchronise after a few symbols, and
 * steps never cross a block end, so a resynchronised chain steps through the very states the true
 * parse will. Each chain logs its state every chunk. Afterwards the true parse (chain 0's end state)
 * walks on until it meets a state in chain 1's log (same bit position, block position and k), which
 * fixes chain 1's absolute block index and DC predictor offset; chain 1's end state then becomes the
 * true parse and meets chain 2's log, and so on. A chain that is never met is simply not used (the
 * result is always exact; only the speed depends on the guesses). */
template <int N> static bool skip_prefix(Clean &cl, const Uni &U, int64_t est, int na, Reader &r_out, int &pred_out)
{
    const uint8_t *base = cl.buf.data();   /* sized for the whole scan at init: never reallocated */
    const int64_t target = (int64_t)na * U.nb;   /* blocks */
    Chain cur;
    enum { CH = 16 };
    if (N > 1 && na >= 2048 * N && est >= 65536 * N && target < (1 << 23)) {
        const int64_t last = est * (N - 1) / N;
        cl.ensure((size_t)last + 65536);
        if (cl.len > (size_t)last + 32768) {
            static thread_local std::vector<Chain> log[N];
            Chain c[N];
            for (int i = 0; i < N; i++) {
                log[i].clear();
                c[i].bp = est * i / N * 8;
            }
            bool ok = true;
            /* lockstep while the chains together have parsed fewer blocks than the target */
            for (;;) {
                int64_t sum = 0, far = 0;
                for (int i = 0; i < N; i++) {
                    sum += c[i].kb >> 7;
                    far = std::max(far, c[i].bp);
                }
                if (sum + N * CH >= target) break;
                const size_t at = (size_t)(far >> 3);
                if (at + 32768 > cl.len && !cl.done) cl.ensure(at + 65536);
                if (cl.done && at + 8192 > cl.len) {
                    ok = false;
                    break;
                }   /* ran off the data */
                for (int i = 1; i < N; i++) log[i].push_back(c[i]);
                uchunk<N, CH>(c, U, base);
            }
            cur = c[0];
            for (int i = 1; ok && i < N; i++) {
                const std::vector<Chain> &L = log[i];
                size_t ri = 0;
                long sync = -1;
                int32_t boff = 0, poff = 0;
                while ((cur.kb >> 7) < target) {
                    while (ri < L.size() && L[ri].bp < cur.bp) ri++;
                    if (ri == L.size()) break;
                    const Chain &g = L[ri];
                    if (g.bp == cur.bp && (g.kb & 127) == (cur.kb & 127) &&
                        (((g.kb ^ cur.kb) >> 7) & (U.nb - 1)) == 0) {
                        sync = (long)ri;
                        boff = (cur.kb >> 7) - (g.kb >> 7);
                        poff = cur.pred - g.pred;
                        break;
                    }
                    const size_t at = (size_t)(cur.bp >> 3);
                    if (at + 32768 > cl.len && !cl.done) cl.ensure(at + 65536);
                    if (at > cl.len) return false;
                    ustep(cur, U, base, 128 * U.nb - 1);
                }
                if (sync < 0) continue;
                /* jump to chain i's end state, or its last logged state at or before the target */
                const int64_t lim = target << 7, sh = (int64_t)boff << 7;
                Chain nx = c[i];
                if ((int64_t)nx.kb + sh > lim) {
                    long k = sync;
                    while (k + 1 < (long)L.size() && (int64_t)L[k + 1].kb + sh <= lim) k++;
                    nx = L[k];
                }
                if ((int64_t)nx.kb + sh > (int64_t)cur.kb) {
                    cur.bp = nx.bp;
                    cur.kb = nx.kb + boff * 128;
                    cur.pred = nx.pred + poff;
                }
            }
        }
    }
    if (!urun(cur, U, target, cl)) return false;
    seek(r_out, base, cur.bp);
    pred_out = cur.pred;
    return true;
}

/* AC coefficients of one block into blk (natural order, dequantised); returns the last zigzag index */
static SJ_INLINE int decode_ac(Reader &r, const Huff &h, const int32_t *qz, int32_t *blk)
{
    int k = 1, last = 0;
    while (k < 64) {
        r.need(32);
        const int32_t f = h.fast[r.peek()];
        if (f) {
            r.drop(f & 31);
            if (f & 0x3000) {
                if (f & 0x1000) break;   /* EOB */
                k += 16;                 /* ZRL */
                continue;
            }
            k += (f >> 8) & 15;
            if (k > 63) break;
            blk[ZZ[k]] = (f >> 16) * qz[k];
            last = k++;
            continue;
        }
        const uint16_t e = h.look[r.peek()];
        int sym;
        if (e) {
            r.drop(e >> 8);
            sym = e & 0xff;
        } else sym = slow_sym(r, h);
        const int s = sym & 15, run = sym >> 4;
        if (s) {
            k += run;
            const int v = extend(r.get(s), s);
            if (k > 63) break;
            blk[ZZ[k]] = v * qz[k];
            last = k++;
        } else if (run == 15) k += 16;
        else break;
    }
    return last;
}

/* Inverse DCT: the libjpeg "islow" integer algorithm (jidctint.c, CONST_BITS 13, PASS1_BITS 2), which
 * turbojpeg uses by default and whose SIMD versions are bit-exact with it, so the pixels match the
 * turbojpeg path exactly. blk: dequantised coefficients in natural order. Writes the block pixels
 * [xa, xb) x [ya, yb) to out (row stride os, origin at pixel (xa, ya)).
 *
 * This function is adapted from jidctint.c of the Independent JPEG Group's libjpeg
 * (Copyright (C) 1991-1998, Thomas G. Lane), which implements the Loeffler-Ligtenberg-Moschytz
 * algorithm; the variable names, fixed-point constants and pass structure follow that file. The changes
 * are the coefficient input format, the partial-block output window and float output. This software is
 * based in part on the work of the Independent JPEG Group; see CREDITS.md for the IJG license terms. */
template <typename T>
static void idct_put(const int32_t *blk, int last, int xa, int xb, int ya, int yb, T *out, ptrdiff_t os)
{
    enum { CB = 13, P1 = 2 };
    const int32_t F0298 = 2446, F0390 = 3196, F0541 = 4433, F0765 = 6270, F0899 = 7373, F1175 = 9633, F1501 = 12299,
                  F1847 = 15137, F1961 = 16069, F2053 = 16819, F2562 = 20995, F3072 = 25172;
    /* sample = x + 128 with x taken as 10-bit two's complement, clamped (libjpeg's range-limit table) */
    auto lim = [](int32_t x) -> T {
        x = ((x + 512) & 1023) - 512 + 128;
        return (T)(x < 0 ? 0 : (x > 255 ? 255 : x));
    };
    if (last == 0) {
        const T v = lim((blk[0] * (1 << P1) + (1 << (P1 + 2))) >> (P1 + 3));
        for (int y = ya; y < yb; y++) {
            T *o = out + (ptrdiff_t)(y - ya) * os;
            for (int x = xa; x < xb; x++) o[x - xa] = v;
        }
        return;
    }
    int32_t ws[64];
    for (int c = 0; c < 8; c++) {
        const int32_t *in = blk + c;
        int32_t *w = ws + c;
        if ((in[8] | in[16] | in[24] | in[32] | in[40] | in[48] | in[56]) == 0) {
            const int32_t dc = in[0] * (1 << P1);
            for (int r = 0; r < 8; r++) w[8 * r] = dc;
            continue;
        }
        int32_t z2 = in[16], z3 = in[48];
        int32_t z1 = (z2 + z3) * F0541;
        int32_t tmp2 = z1 + z3 * -F1847, tmp3 = z1 + z2 * F0765;
        z2 = in[0];
        z3 = in[32];
        int32_t tmp0 = (z2 + z3) * (1 << CB), tmp1 = (z2 - z3) * (1 << CB);
        const int32_t t10 = tmp0 + tmp3, t13 = tmp0 - tmp3, t11 = tmp1 + tmp2, t12 = tmp1 - tmp2;
        tmp0 = in[56];
        tmp1 = in[40];
        tmp2 = in[24];
        tmp3 = in[8];
        z1 = tmp0 + tmp3;
        z2 = tmp1 + tmp2;
        z3 = tmp0 + tmp2;
        int32_t z4 = tmp1 + tmp3;
        const int32_t z5 = (z3 + z4) * F1175;
        tmp0 *= F0298;
        tmp1 *= F2053;
        tmp2 *= F3072;
        tmp3 *= F1501;
        z1 *= -F0899;
        z2 *= -F2562;
        z3 *= -F1961;
        z4 *= -F0390;
        z3 += z5;
        z4 += z5;
        tmp0 += z1 + z3;
        tmp1 += z2 + z4;
        tmp2 += z2 + z3;
        tmp3 += z1 + z4;
        const int sh = CB - P1;
        const int32_t rd = 1 << (sh - 1);
        w[0] = (t10 + tmp3 + rd) >> sh;
        w[56] = (t10 - tmp3 + rd) >> sh;
        w[8] = (t11 + tmp2 + rd) >> sh;
        w[48] = (t11 - tmp2 + rd) >> sh;
        w[16] = (t12 + tmp1 + rd) >> sh;
        w[40] = (t12 - tmp1 + rd) >> sh;
        w[24] = (t13 + tmp0 + rd) >> sh;
        w[32] = (t13 - tmp0 + rd) >> sh;
    }
    for (int y = ya; y < yb; y++) {
        const int32_t *w = ws + 8 * y;
        T *o = out + (ptrdiff_t)(y - ya) * os;
        T px[8];
        if ((w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) == 0) {
            const T v = lim((w[0] + (1 << (P1 + 2))) >> (P1 + 3));
            for (int x = xa; x < xb; x++) o[x - xa] = v;
            continue;
        }
        int32_t z2 = w[2], z3 = w[6];
        int32_t z1 = (z2 + z3) * F0541;
        int32_t tmp2 = z1 + z3 * -F1847, tmp3 = z1 + z2 * F0765;
        int32_t tmp0 = (w[0] + w[4]) * (1 << CB), tmp1 = (w[0] - w[4]) * (1 << CB);
        const int32_t t10 = tmp0 + tmp3, t13 = tmp0 - tmp3, t11 = tmp1 + tmp2, t12 = tmp1 - tmp2;
        tmp0 = w[7];
        tmp1 = w[5];
        tmp2 = w[3];
        tmp3 = w[1];
        z1 = tmp0 + tmp3;
        z2 = tmp1 + tmp2;
        z3 = tmp0 + tmp2;
        int32_t z4 = tmp1 + tmp3;
        const int32_t z5 = (z3 + z4) * F1175;
        tmp0 *= F0298;
        tmp1 *= F2053;
        tmp2 *= F3072;
        tmp3 *= F1501;
        z1 *= -F0899;
        z2 *= -F2562;
        z3 *= -F1961;
        z4 *= -F0390;
        z3 += z5;
        z4 += z5;
        tmp0 += z1 + z3;
        tmp1 += z2 + z4;
        tmp2 += z2 + z3;
        tmp3 += z1 + z4;
        const int sh = CB + P1 + 3;
        const int32_t rd = 1 << (sh - 1);
        px[0] = lim((t10 + tmp3 + rd) >> sh);
        px[7] = lim((t10 - tmp3 + rd) >> sh);
        px[1] = lim((t11 + tmp2 + rd) >> sh);
        px[6] = lim((t11 - tmp2 + rd) >> sh);
        px[2] = lim((t12 + tmp1 + rd) >> sh);
        px[5] = lim((t12 - tmp1 + rd) >> sh);
        px[3] = lim((t13 + tmp0 + rd) >> sh);
        px[4] = lim((t13 - tmp0 + rd) >> sh);
        for (int x = xa; x < xb; x++) o[x - xa] = px[x];
    }
}

/* SHARP_JPEG_SERIAL=1: single-chain parse (for comparisons) */
static bool getenv_serial()
{
    static const bool v = [] {
        const char *e = getenv("SHARP_JPEG_SERIAL");
        return e && *e == '1';
    }();
    return v;
}

/* SHARP_JPEG_CHAINS=1..4: parse chains for the rows above the crop (default 3, the fastest on Zen 5) */
static int jpeg_chains()
{
    static const int v = [] {
        const char *e = getenv("SHARP_JPEG_CHAINS");
        const int n = e ? atoi(e) : 3;
        return n < 1 ? 1 : (n > 4 ? 4 : n);
    }();
    return v;
}

static inline uint16_t be16(const uint8_t *p) { return (uint16_t)((p[0] << 8) | p[1]); }

} // namespace

int jpeg_luma_size(const uint8_t *j, size_t size, int *W, int *H)
{
    size_t i = 2;
    if (size < 4 || j[0] != 0xFF || j[1] != 0xD8) return -1;
    while (i + 4 <= size) {
        if (j[i] != 0xFF) return -1;
        const int m = j[i + 1];
        if (m == 0xFF) {
            i++;
            continue;
        }
        const size_t L = be16(j + i + 2);
        if (m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC) {
            if (i + 9 > size) return -1;
            *H = be16(j + i + 5);
            *W = be16(j + i + 7);
            return 0;
        }
        i += 2 + L;
    }
    return -1;
}

namespace {

/* per-thread decoder state, shared by the float and the uint8 output */
struct CropState {
    Huff dc[4], ac[4];
    Clean cl;
};

CropState &crop_state()
{
    static thread_local CropState st;
    return st;
}

Uni &crop_uni()
{
    static thread_local Uni uni;
    return uni;
}

/* Decode the luma of [x0, x1) x [y0, y1) into out (T = float or uint8_t, row stride os elements). */
template <typename T> int luma_crop(const uint8_t *j, size_t size, int x0, int y0, int x1, int y1, T *out, ptrdiff_t os)
{
    if (size < 4 || j[0] != 0xFF || j[1] != 0xD8) return -1;
    CropState &st = crop_state();
    Huff *hdc = st.dc, *hac = st.ac;
    for (int t = 0; t < 4; t++) hdc[t].present = hac[t].present = false;
    int32_t q[4][64];
    bool qok[4] = {false, false, false, false};
    int W = 0, H = 0, nc = 0, restart = 0;
    struct Comp {
        int id, h, v, tq, td, ta;
    } comp[4];
    bool sof = false, adobe_rgb = false;
    size_t i = 2;
    for (;;) {
        if (i + 4 > size || j[i] != 0xFF) return -2;
        const int m = j[i + 1];
        if (m == 0xFF) {
            i++;
            continue;
        }
        const size_t L = be16(j + i + 2);
        const uint8_t *s = j + i + 4;
        if (L < 2 || i + 2 + L > size) return -2;
        if (m == 0xDB) {                             /* DQT */
            size_t o = 0;
            while (o + 1 < L - 2) {
                const int pq = s[o] >> 4, tq = s[o] & 15;
                if (tq > 3 || o + 1 + (pq ? 128 : 64) > L - 2) return -3;
                o++;
                for (int k = 0; k < 64; k++) q[tq][k] = pq ? be16(s + o + 2 * k) : s[o + k];
                o += pq ? 128 : 64;
                qok[tq] = true;
            }
        } else if (m == 0xC4) {                      /* DHT */
            size_t o = 0;
            while (o + 17 <= L - 2) {
                const int tc = s[o] >> 4, th = s[o] & 15;
                if (tc > 1 || th > 3) return -3;
                int nv = 0;
                for (int k = 0; k < 16; k++) nv += s[o + 1 + k];
                if (nv > 256 || o + 17 + nv > L - 2) return -3;
                Huff &hh = tc ? hac[th] : hdc[th];
                if (!hh.build(s + o + 1, s + o + 17, nv, tc == 1)) return -3;
                o += 17 + (size_t)nv;
            }
        } else if (m == 0xC0 || m == 0xC1) {         /* SOF0 / SOF1 */
            if (L < 8 || s[0] != 8) return -4;
            H = be16(s + 1);
            W = be16(s + 3);
            nc = s[5];
            if ((nc != 1 && nc != 3) || L < 8 + 3 * (size_t)nc) return -4;
            for (int c = 0; c < nc; c++) {
                comp[c].id = s[6 + 3 * c];
                comp[c].h = s[7 + 3 * c] >> 4;
                comp[c].v = s[7 + 3 * c] & 15;
                comp[c].tq = s[8 + 3 * c];
                if (comp[c].h < 1 || comp[c].h > 4 || comp[c].v < 1 || comp[c].v > 4 || comp[c].tq > 3) return -4;
            }
            sof = true;
        } else if (m >= 0xC2 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC) {
            return -4;                               /* progressive, lossless, arithmetic */
        } else if (m == 0xDD) {
            if (L < 4) return -2;
            restart = be16(s);
        } else if (m == 0xEE && L >= 14 && !memcmp(s, "Adobe", 5)) {
            adobe_rgb = s[11] == 0;
        } else if (m == 0xDA) {                      /* SOS */
            if (!sof) return -5;
            const int ns = s[0];
            if (ns != nc || L < 6 + 2 * (size_t)ns) return -5;   /* non-interleaved multi-scan: fall back */
            for (int c = 0; c < ns; c++) {
                if (comp[c].id != s[1 + 2 * c]) return -5;
                comp[c].td = s[2 + 2 * c] >> 4;
                comp[c].ta = s[2 + 2 * c] & 15;
                if (comp[c].td > 3 || comp[c].ta > 3 || !hdc[comp[c].td].present || !hac[comp[c].ta].present) return -5;
            }
            if (s[1 + 2 * ns] != 0 || s[2 + 2 * ns] != 63 || s[3 + 2 * ns] != 0) return -5;
            i += 2 + L;
            break;
        } else if (m == 0xD8 || m == 0xD9) {
            return -2;
        }
        i += 2 + L;
    }
    if (adobe_rgb && nc == 3) return -4;
    if (x0 < 0 || y0 < 0 || x1 > W || y1 > H || x1 <= x0 || y1 <= y0) return -6;
    int hmax = 1, vmax = 1;
    for (int c = 0; c < nc; c++) {
        hmax = std::max(hmax, comp[c].h);
        vmax = std::max(vmax, comp[c].v);
    }
    if (nc == 1) {
        comp[0].h = comp[0].v = 1;
        hmax = vmax = 1;
    }
    if (comp[0].h != hmax || comp[0].v != vmax || !qok[comp[0].tq]) return -4;
    const int mcuw = 8 * hmax, mcuh = 8 * vmax;
    const int mx_n = (W + mcuw - 1) / mcuw;
    const int my_end = std::min((H + mcuh - 1) / mcuh, (y1 + mcuh - 1) / mcuh);
    int32_t qz[64];
    for (int k = 0; k < 64; k++) qz[k] = q[comp[0].tq][k];   /* DQT is stored in zigzag order */
    const Huff &yd = hdc[comp[0].td], &ya = hac[comp[0].ta];
    const int yh = comp[0].h, yv = comp[0].v;
    const int mxa = x0 / mcuw, mxb = (x1 + mcuw - 1) / mcuw;   /* MCU columns with luma blocks of the crop */
    Clean &cl = st.cl;
    cl.init(j + i, j + size);
    cl.ensure(1 << 16);
    Reader r;
    r.p = cl.buf.data();
    int pred0 = 0, todo = restart, my0 = 0;
    size_t rst_i = 0;
    alignas(64) int32_t blk[64];
    if (!restart && y0 / mcuh > 0 && !getenv_serial()) {
        /* the MCU rows above the crop: parse only (branch-free state machine, two chains) */
        int pair_of_block[10], np = 0, nb = 0, cpair[4];
        const Huff *pd[3], *pa[3];
        for (int c = 0; c < nc; c++) {
            int pi = 0;
            while (pi < np && !(pd[pi] == &hdc[comp[c].td] && pa[pi] == &hac[comp[c].ta] && (pi > 0) == (c > 0))) pi++;
            if (pi == np) {
                pd[np] = &hdc[comp[c].td];
                pa[np] = &hac[comp[c].ta];
                np++;
            }
            cpair[c] = pi;
        }
        for (int c = 0; c < nc; c++)
            for (int k = comp[c].h * comp[c].v; k > 0; k--)
                if (nb < 10) pair_of_block[nb++] = cpair[c];
                else nb = 11;
        Uni &uni = crop_uni();
        uni_build(uni, pair_of_block, nb, pd, pa, np);
        if (uni.ok) {
            my0 = y0 / mcuh;
            const int my_all = (H + mcuh - 1) / mcuh;
            const int64_t est = (int64_t)((double)(size - i) * my0 / my_all);
            bool ok;
            switch (jpeg_chains()) {
            case 1: ok = skip_prefix<1>(cl, uni, est, my0 * mx_n, r, pred0); break;
            case 2: ok = skip_prefix<2>(cl, uni, est, my0 * mx_n, r, pred0); break;
            case 3: ok = skip_prefix<3>(cl, uni, est, my0 * mx_n, r, pred0); break;
            default: ok = skip_prefix<4>(cl, uni, est, my0 * mx_n, r, pred0); break;
            }
            if (!ok) return -7;
        }
    }
    for (int my = my0; my < my_end; my++) {
        const bool rows_in = (my + 1) * mcuh > y0;
        for (int mx = 0; mx < mx_n; mx++) {
            {   /* keep >= 32 KB of clean data ahead of the reader (an MCU needs far less) */
                const size_t pos = (size_t)(r.p - cl.buf.data());
                if (pos + 32768 > cl.len && !cl.done) cl.ensure(pos + 65536);
                if (pos > cl.len) return -7;   /* past the data: corrupt stream (the caller falls back) */
            }
            if (restart) {
                if (todo == 0) {
                    /* the next interval starts at the next recorded RST position */
                    if (rst_i < cl.rst.size()) r.p = cl.buf.data() + cl.rst[rst_i++];
                    r.buf = 0;
                    r.n = 0;
                    pred0 = 0;
                    todo = restart;
                }
                todo--;
            }
            const bool decode = rows_in && mx >= mxa && mx < mxb;
            for (int by = 0; by < yv; by++)
                for (int bx = 0; bx < yh; bx++) {
                    const int px = mx * mcuw + 8 * bx, py = my * mcuh + 8 * by;
                    if (!(decode && px + 8 > x0 && px < x1 && py + 8 > y0 && py < y1)) {
                        pred0 += skip_yblock(r, yd, ya);
                    } else {
                        pred0 += dc_diff(r, yd);
                        memset(blk, 0, sizeof blk);
                        blk[0] = pred0 * qz[0];
                        const int last = decode_ac(r, ya, qz, blk);
                        const int xa = std::max(x0 - px, 0), xb = std::min(x1 - px, 8);
                        const int ya_ = std::max(y0 - py, 0), yb = std::min(y1 - py, 8);
                        idct_put(blk, last, xa, xb, ya_, yb, out + (ptrdiff_t)(py + ya_ - y0) * os + (px + xa - x0),
                                 os);
                    }
                }
            for (int c = 1; c < nc; c++) {
                const Huff &hd = hdc[comp[c].td], &ha = hac[comp[c].ta];
                for (int k = comp[c].h * comp[c].v; k > 0; k--) { skip_block(r, hd, ha); }
            }
        }
    }
    return 0;
}

} // namespace

/* Decode the luma of [x0, x1) x [y0, y1) into out (float, row stride x1 - x0). 0 = ok; negative =
 * unsupported stream or error before any output (the caller falls back to turbojpeg). */
int jpeg_luma_crop(const uint8_t *j, size_t size, int x0, int y0, int x1, int y1, float *out)
{ return luma_crop<float>(j, size, x0, y0, x1, y1, out, (ptrdiff_t)x1 - x0); }

/* The same pixels as uint8 (row stride os >= x1 - x0 bytes): the turbojpeg TJPF_GRAY crop, exactly. */
int jpeg_luma_crop_u8(const uint8_t *j, size_t size, int x0, int y0, int x1, int y1, uint8_t *out, ptrdiff_t os)
{
    if (os < (ptrdiff_t)x1 - x0) return -6;
    return luma_crop<uint8_t>(j, size, x0, y0, x1, y1, out, os);
}

} // namespace sharp
