/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests of the subject finder's max-flow (src/maxflow.h, header only): the cut against a plain reference
 * max-flow (Dinic) on random 8-connected grid graphs like the finder's, and graph reuse (terminal
 * capacities changed after run(), run() again) against a new graph with the new capacities. */
#include "../src/maxflow.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <queue>
#include <vector>

static int fails = 0;
#define CHECK(cond, ...)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            fails++;                                                                                                   \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                                \
            printf(__VA_ARGS__);                                                                                       \
            printf("\n");                                                                                              \
        }                                                                                                              \
    } while (0)

static uint32_t rng = 2024u;
static uint32_t urand()
{
    rng = rng * 1664525u + 1013904223u;
    return rng >> 8;
}

struct Graph {
    int n = 0;
    std::vector<int> cs, ck;                 /* terminal capacities */
    std::vector<int> ei, ej, ec;             /* n-links (both directions ec) */
};

/* w x h grid, 8-connected like the finder's (right, down, down-right, down-left); terminal capacities
 * mostly small against the n-links (a flat region), a few "hard" seeds. mode 0: contrasty n-links;
 * 1: flat, all n-links alike; 2: exact ties (unary in -2..2, many 0, all n-links equal), where many
 * minimum cuts exist and only the smallest source side is unique */
static Graph grid(int w, int h, int mode)
{
    Graph g;
    g.n = w * h;
    g.cs.assign(g.n, 0);
    g.ck.assign(g.n, 0);
    const int DX[4] = {1, 0, 1, -1}, DY[4] = {0, 1, 1, 1};
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int i = y * w + x;
            int u = mode == 2 ? (int)(urand() % 5) - 2 : (int)(urand() % 129) - 64;   /* net unary, small */
            if (u > 0) g.cs[i] = u;
            else g.ck[i] = -u;
            if (urand() % 97 == 0) g.cs[i] = 1 << 24;
            for (int d = 0; d < 4; d++) {
                int xx = x + DX[d], yy = y + DY[d];
                if (xx < 0 || xx >= w || yy >= h) continue;
                int c = mode == 1 ? 1280 - (int)(urand() % 64) : (int)(urand() % 1400);
                if (d >= 2) c = c * 7 / 10;
                if (mode == 2) c = 64;
                if (c <= 0) continue;
                g.ei.push_back(i);
                g.ej.push_back(yy * w + xx);
                g.ec.push_back(c);
            }
        }
    return g;
}

/* reference: Dinic on an explicit graph with source n and sink n + 1; returns the source side of the
 * minimum cut with the smallest source side (reachable from the source in the final residual graph) */
static std::vector<uint8_t> dinic_cut(const Graph &G, int64_t *flow)
{
    const int S = G.n, T = G.n + 1, N = G.n + 2;
    struct E {
        int to;
        int64_t c;
    };
    std::vector<E> es;
    std::vector<std::vector<int>> adj(N);
    auto add = [&](int a, int b, int64_t c, int64_t rc) {
        adj[a].push_back((int)es.size());
        es.push_back({b, c});
        adj[b].push_back((int)es.size());
        es.push_back({a, rc});
    };
    for (int i = 0; i < G.n; i++) {
        if (G.cs[i]) add(S, i, G.cs[i], 0);
        if (G.ck[i]) add(i, T, G.ck[i], 0);
    }
    for (size_t k = 0; k < G.ei.size(); k++) add(G.ei[k], G.ej[k], G.ec[k], G.ec[k]);
    std::vector<int> lvl(N), it(N);
    int64_t total = 0;
    for (;;) {
        std::fill(lvl.begin(), lvl.end(), -1);
        std::queue<int> q;
        lvl[S] = 0;
        q.push(S);
        while (!q.empty()) {
            int v = q.front();
            q.pop();
            for (int e : adj[v])
                if (es[e].c > 0 && lvl[es[e].to] < 0) {
                    lvl[es[e].to] = lvl[v] + 1;
                    q.push(es[e].to);
                }
        }
        if (lvl[T] < 0) break;
        std::fill(it.begin(), it.end(), 0);
        /* iterative blocking-flow DFS */
        for (;;) {
            std::vector<int> path;   /* edge indices */
            int v = S;
            bool found = false;
            while (true) {
                if (v == T) {
                    found = true;
                    break;
                }
                bool adv = false;
                for (; it[v] < (int)adj[v].size(); it[v]++) {
                    int e = adj[v][it[v]];
                    if (es[e].c > 0 && lvl[es[e].to] == lvl[v] + 1) {
                        path.push_back(e);
                        v = es[e].to;
                        adv = true;
                        break;
                    }
                }
                if (!adv) {
                    if (v == S) break;
                    lvl[v] = -1;   /* dead end */
                    int e = path.back();
                    path.pop_back();
                    v = es[e ^ 1].to;
                    it[v]++;
                }
            }
            if (!found) break;
            int64_t b = INT64_MAX;
            for (int e : path) b = std::min(b, es[e].c);
            for (int e : path) {
                es[e].c -= b;
                es[e ^ 1].c += b;
            }
            total += b;
        }
    }
    std::vector<uint8_t> src(G.n, 0), seen(N, 0);
    std::queue<int> q;
    seen[S] = 1;
    q.push(S);
    while (!q.empty()) {
        int v = q.front();
        q.pop();
        for (int e : adj[v])
            if (es[e].c > 0 && !seen[es[e].to]) {
                seen[es[e].to] = 1;
                q.push(es[e].to);
            }
    }
    for (int i = 0; i < G.n; i++) src[i] = seen[i];
    *flow = total;
    return src;
}

static std::vector<uint8_t> bk_cut(const Graph &G, int64_t *flow)
{
    sharp::MaxFlow g(G.n, (int)G.ei.size());
    for (int i = 0; i < G.n; i++) g.add_tweights(i, G.cs[i], G.ck[i]);
    for (size_t k = 0; k < G.ei.size(); k++) g.add_edge(G.ei[k], G.ej[k], G.ec[k], G.ec[k]);
    *flow = g.run();
    std::vector<uint8_t> s(G.n);
    for (int i = 0; i < G.n; i++) s[i] = (uint8_t)g.is_source(i);
    return s;
}

static void test_against_reference()
{
    const int sizes[4][2] = {{7, 5}, {24, 17}, {40, 31}, {61, 45}};
    for (int flat = 0; flat < 3; flat++)
        for (const auto &sz : sizes)
            for (int rep = 0; rep < 3; rep++) {
                Graph G = grid(sz[0], sz[1], flat);
                int64_t f0 = 0, f1 = 0;
                std::vector<uint8_t> a = dinic_cut(G, &f0), b = bk_cut(G, &f1);
                CHECK(f0 == f1, "flow %lld vs reference %lld (%dx%d flat %d)", (long long)f1, (long long)f0, sz[0],
                      sz[1], flat);
                CHECK(a == b, "cut differs from the reference (%dx%d flat %d)", sz[0], sz[1], flat);
            }
}

/* reuse: a sequence of terminal capacities on one graph, each run from the previous residual graph, gives
 * the cut of a new graph with those capacities (the GrabCut rounds and the fallback seeds of the finder) */
static void test_reuse()
{
    for (int flat = 0; flat < 3; flat++)
        for (int rep = 0; rep < 4; rep++) {
            const int w = 50 + rep * 13, h = 37 + rep * 7;
            Graph G = grid(w, h, flat);
            sharp::MaxFlow g(G.n, (int)G.ei.size());
            std::vector<int> net(G.n, 0);
            for (size_t k = 0; k < G.ei.size(); k++) g.add_edge(G.ei[k], G.ej[k], G.ec[k], G.ec[k]);
            for (int round = 0; round < 5; round++) {
                if (round > 0) {
                    /* new terminal capacities: small changes everywhere, the seeds moved in round 3 */
                    for (int i = 0; i < G.n; i++) {
                        int t = G.cs[i] - G.ck[i];
                        if (t == (1 << 24)) {
                            if (round == 3) t = 0;
                        } else {
                            t += flat == 2 ? (int)(urand() % 5) - 2 : (int)(urand() % 41) - 20;
                            if (round == 3 && urand() % 89 == 0) t = 1 << 24;
                        }
                        G.cs[i] = t > 0 ? t : 0;
                        G.ck[i] = t < 0 ? -t : 0;
                    }
                }
                for (int i = 0; i < G.n; i++) {
                    int t = G.cs[i] - G.ck[i], d = t - net[i];
                    if (d > 0) g.add_tweights(i, d, 0);
                    else if (d < 0) g.add_tweights(i, 0, -d);
                    net[i] = t;
                }
                g.run();
                std::vector<uint8_t> warm(G.n);
                for (int i = 0; i < G.n; i++) warm[i] = (uint8_t)g.is_source(i);
                int64_t f = 0;
                std::vector<uint8_t> fresh = bk_cut(G, &f), ref = dinic_cut(G, &f);
                CHECK(warm == fresh, "reuse: cut differs from a new graph (%dx%d flat %d round %d)", w, h, flat, round);
                CHECK(fresh == ref, "cut differs from the reference (%dx%d flat %d round %d)", w, h, flat, round);
            }
        }
}

int main()
{
    test_against_reference();
    test_reuse();
    if (fails) {
        printf("%d failure(s)\n", fails);
        return 1;
    }
    printf("maxflow_test: all passed\n");
    return 0;
}
