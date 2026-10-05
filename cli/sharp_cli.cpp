/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp_cli: measure CR3 / JPEG frames from a manifest CSV, print features and timing.
 *
 *   sharp_cli [--isa scalar|avx2|avx512|neon] [--threads N] [--repeat K] [--out features.csv] manifest.csv
 *   sharp_cli [--isa ...] --one FILE.CR3 x0 y0 x1 y1 [iso]
 *
 * The manifest needs the columns path, af_box ("x0,y0,x1,y1") and iso (others are ignored);
 * --box-col picks another box column (e.g. subj_box). Rows with an empty box are skipped.
 * Timing: the measurement alone (sharp_features.ms, per frame) and the whole pass (file read +
 * cropped JPEG decode + measurement), single call per frame, spread over the worker threads.
 */
#include "sharp.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

struct Row {
    std::string path;
    int box[4];
    float iso;
    bool ok;
};

static std::vector<std::string> split_csv(const std::string &line)
{
    std::vector<std::string> out;
    std::string cur;
    bool q = false;
    for (size_t i = 0; i < line.size(); i++) {
        char c = line[i];
        if (q) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    cur += '"';
                    i++;
                } else q = false;
            } else cur += c;
        } else if (c == '"') q = true;
        else if (c == ',') {
            out.push_back(cur);
            cur.clear();
        } else if (c != '\r') cur += c;
    }
    out.push_back(cur);
    return out;
}

static bool parse_box(const std::string &s, int b[4])
{ return sscanf(s.c_str(), "%d,%d,%d,%d", &b[0], &b[1], &b[2], &b[3]) == 4; }

static void print_row(FILE *f, const std::string &path, const sharp_features &r, int rc)
{
    fprintf(
        f, "%s,%d,%d,%d,%d,%d,%d,%d,%.5g,%.5g,%.5g,%.5g,%d,%d,%d,%.5g,%.5g,%.5g,%.5g,%.5g,%.5g,%.5g,%d,%d,%.5g,%s,%.3f",
        path.c_str(), rc, r.crop_w, r.crop_h, r.box.x0, r.box.y0, r.box.x1, r.box.y1, r.noise_sigma, r.es_q50, r.es_q75,
        r.es_max, r.tiles, r.tiles_total, r.edge_px, r.hf_snr, r.hp_snr, r.band_energy, r.hp_energy, r.ob_med, r.ob_q25,
        r.ob_q75, r.ob_n, r.ob_cand, r.p_sharp, sharp_level_name(r.level), r.ms);
    fprintf(f, ",%.5g,%.5g,%.5g,%d,%.5g,%.5g,%.5g,%.5g,%d,%.5g,%d,%.5g,%.5g\n", r.noise_ref, r.es_n50, r.es_n75,
            r.tiles_n, r.hf_n, r.hp_n, r.es_c50, r.es_c75, r.tiles_c, r.tx, r.tx_ok, r.tx_s, r.p_tex);
}

static const char *HEADER =
    "path,rc,crop_w,crop_h,bx0,by0,bx1,by1,noise_sigma,es_q50,es_q75,es_max,tiles,tiles_total,edge_px,"
    "hf_snr,hp_snr,band_energy,hp_energy,ob_med,ob_q25,ob_q75,ob_n,ob_cand,p_sharp,band,ms,"
    "noise_ref,es_n50,es_n75,tiles_n,hf_n,hp_n,es_c50,es_c75,tiles_c,tx,tx_ok,tx_s,p_tex\n";

int main(int argc, char **argv)
{
    int threads = 1, repeat = 1;
    std::string out, manifest, boxcol = "af_box";
    bool one = false;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--isa" && i + 1 < argc) {
            std::string v = argv[++i];
            int isa = v == "scalar"   ? SHARP_ISA_SCALAR
                      : v == "avx2"   ? SHARP_ISA_AVX2
                      : v == "avx512" ? SHARP_ISA_AVX512
                      : v == "neon"   ? SHARP_ISA_NEON
                                      : -1;
            if (isa < 0 || sharp_set_isa(isa, nullptr) != IC_OK) {
                fprintf(stderr, "ISA %s not available on this CPU\n", v.c_str());
                return 2;
            }
        } else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
        else if (a == "--repeat" && i + 1 < argc) repeat = atoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out = argv[++i];
        else if (a == "--box-col" && i + 1 < argc) boxcol = argv[++i];
        else if (a == "--one") one = true;
        else pos.push_back(a);
    }
    int best = SHARP_ISA_SCALAR;
    for (int i = SHARP_ISA_SCALAR; i <= SHARP_ISA_NEON; i++) {
        int32_t av = 0;
        if (sharp_isa_available(i, &av) == IC_OK && av) best = i;
    }
    int32_t cur = 0;
    sharp_get_isa(&cur);
    fprintf(stderr, "sharp ABI %d, isa %s (best %s)\n", (int)sharp_abi_version(), sharp_isa_name(cur),
            sharp_isa_name(best));
    if (one) {
        if (pos.size() < 5) {
            fprintf(stderr, "usage: --one FILE x0 y0 x1 y1 [iso]\n");
            return 2;
        }
        int b[4] = {atoi(pos[1].c_str()), atoi(pos[2].c_str()), atoi(pos[3].c_str()), atoi(pos[4].c_str())};
        float iso = pos.size() > 5 ? (float)atof(pos[5].c_str()) : 0.0f;
        sharp_features f;
        const ic_box ib = {b[0], b[1], b[2], b[3]};
        int rc = sharp_measure_cr3(pos[0].c_str(), &ib, iso, &f);
        if (rc != IC_OK) fprintf(stderr, "%s: %s\n", pos[0].c_str(), sharp_last_error());
        fputs(HEADER, stdout);
        print_row(stdout, pos[0], f, rc);
        return rc == 0 ? 0 : 1;
    }
    if (pos.empty()) {
        fprintf(stderr, "usage: sharp_cli [--isa X] [--threads N] [--repeat K] [--out F] manifest.csv\n");
        return 2;
    }
    manifest = pos[0];
    std::ifstream in(manifest);
    if (!in) {
        fprintf(stderr, "cannot read %s\n", manifest.c_str());
        return 2;
    }
    std::string line;
    std::getline(in, line);
    auto hdr = split_csv(line);
    int ipath = -1, ibox = -1, iiso = -1;
    for (size_t i = 0; i < hdr.size(); i++) {
        if (hdr[i] == "path") ipath = (int)i;
        if (hdr[i] == boxcol) ibox = (int)i;
        if (hdr[i] == "iso") iiso = (int)i;
    }
    if (ipath < 0 || ibox < 0) {
        fprintf(stderr, "manifest needs columns path and %s\n", boxcol.c_str());
        return 2;
    }
    std::vector<Row> rows;
    while (std::getline(in, line)) {
        auto c = split_csv(line);
        if ((int)c.size() <= std::max(ipath, ibox)) continue;
        Row r;
        r.path = c[(size_t)ipath];
        r.ok = parse_box(c[(size_t)ibox], r.box);
        r.iso = iiso >= 0 && (int)c.size() > iiso ? (float)atof(c[(size_t)iiso].c_str()) : 0.0f;
        if (r.ok) rows.push_back(r);
    }
    int n = (int)rows.size();
    std::vector<const char *> paths(n);
    std::vector<ic_box> boxes((size_t)n);
    std::vector<float> isos(n);
    for (int i = 0; i < n; i++) {
        paths[i] = rows[i].path.c_str();
        boxes[i] = {rows[i].box[0], rows[i].box[1], rows[i].box[2], rows[i].box[3]};
        isos[i] = rows[i].iso;
    }
    std::vector<sharp_features> feats(n);
    std::vector<ic_status> rc(n);
    double best_total = 1e30, best_meas = 1e30;
    for (int k = 0; k < repeat; k++) {
        auto t0 = std::chrono::steady_clock::now();
        int32_t ok = 0;
        sharp_measure_cr3_batch(n, paths.data(), boxes.data(), isos.data(), threads, feats.data(), rc.data(), &ok);
        double total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double meas = 0;
        for (int i = 0; i < n; i++) meas += feats[i].ms;
        best_total = std::min(best_total, total);
        best_meas = std::min(best_meas, meas);
        fprintf(
            stderr,
            "pass %d: %d/%d ok, %d threads: %.1f ms total = %.2f ms/frame wall; measure %.2f ms/frame (thread time)\n",
            k + 1, ok, n, threads, total, total / n, meas / n);
    }
    if (threads == 1) {
        double st[16];
        sharp_profile_ms(st, 1);
        fprintf(stderr, "stages ms/frame:");
        for (int i = 0; i < 11; i++) fprintf(stderr, " %d:%.2f", i, st[i] / n / repeat);
        fprintf(stderr, "\n");
    }
    fprintf(stderr, "best: %.2f ms/frame wall (%d threads), measure %.2f ms/frame single-call\n", best_total / n,
            threads, best_meas / n);
    FILE *f = out.empty() ? stdout : fopen(out.c_str(), "w");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", out.c_str());
        return 2;
    }
    fputs(HEADER, f);
    for (int i = 0; i < n; i++) print_row(f, rows[i].path, feats[i], rc[i]);
    if (f != stdout) fclose(f);
    return 0;
}
