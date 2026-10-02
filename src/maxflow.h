/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Boykov-Kolmogorov max-flow / min-cut (Y. Boykov, V. Kolmogorov, "An experimental comparison of
 * min-cut/max-flow algorithms for energy minimization in vision", PAMI 2004), written for the subject
 * finder's grid graphs. Integer capacities, index-based storage, no globals: one instance per call.
 *
 *   MaxFlow g(n_nodes, n_edges_hint);
 *   g.add_tweights(i, cap_source, cap_sink);   // cost of cutting i from the source / from the sink
 *   g.add_edge(i, j, cap, rev_cap);
 *   g.run();  g.is_source(i)                   // source side = label 1
 *
 * The augment, orphan-adoption and terminal-weight code follows Vladimir Kolmogorov and Yuri Boykov's
 * reference implementation MAXFLOW version 3.0x (maxflow.cpp, graph.h; Copyright 2001-2006 Vladimir
 * Kolmogorov and Yuri Boykov, distributed under the GNU GPL), translated to index-based storage; the search
 * trees are rebuilt on every run(). See CREDITS.md.
 *
 * is_source() is the set of nodes reachable from the source in the residual graph of the maximum flow.
 * That set is the same for every maximum flow (the smallest source side of a minimum cut), so the result
 * does not depend on the order of augmentations or orphan adoptions, nor on the flow a run starts from.
 *
 * Reuse (Kohli and Torr's dynamic graph cuts): after run(), more add_tweights() calls may change the
 * terminal capacities (pass the difference to the previous capacities; the n-link capacities must stay)
 * and run() may be called again. It starts from the residual graph of the previous run, which is a valid
 * flow for the new capacities, and gives the same is_source() as a new graph with the new capacities.
 */
#pragma once
#include <cstdint>
#include <vector>

namespace sharp {

class MaxFlow {
  public:
    typedef int32_t cap_t;

    MaxFlow(int n, int edge_hint)
    {
        nodes_.resize(n);
        arcs_.reserve(2 * (size_t)edge_hint);
    }

    void add_tweights(int i, cap_t cs, cap_t ck)
    {
        Node &v = nodes_[i];
        cap_t d = v.tr;
        if (d > 0) cs += d;
        else ck -= d;
        flow_ += cs < ck ? cs : ck;
        v.tr = cs - ck;
    }

    void add_edge(int i, int j, cap_t cap, cap_t rev)
    {
        int a = (int)arcs_.size();
        arcs_.push_back(Arc{j, nodes_[i].first, cap});
        nodes_[i].first = a;
        arcs_.push_back(Arc{i, nodes_[j].first, rev});
        nodes_[j].first = a + 1;
    }

    int64_t run()
    {
        const int n = (int)nodes_.size();
        qf_[0] = qf_[1] = ql_[0] = ql_[1] = -1;
        orph_.clear();
        orph_head_ = 0;
        time_ = 0;
        for (int i = 0; i < n; i++) {
            Node &v = nodes_[i];
            v.next = -1;
            v.ts = 0;
            if (v.tr > 0) {
                v.sink = 0;
                v.parent = TERMINAL;
                set_active(i);
                v.dist = 1;
            } else if (v.tr < 0) {
                v.sink = 1;
                v.parent = TERMINAL;
                set_active(i);
                v.dist = 1;
            } else {
                v.parent = NONE;
            }
        }
        int cur = -1;
        for (;;) {
            int i = cur;
            if (i >= 0) {
                nodes_[i].next = -1;
                if (nodes_[i].parent == NONE) i = -1;
            }
            if (i < 0) {
                i = next_active();
                if (i < 0) break;
            }
            Node &v = nodes_[i];
            int a = -1;
            if (!v.sink) {
                for (a = v.first; a >= 0; a = arcs_[a].next) {
                    if (!arcs_[a].r) continue;
                    int j = arcs_[a].head;
                    Node &u = nodes_[j];
                    if (u.parent == NONE) {
                        u.sink = 0;
                        u.parent = a ^ 1;
                        u.phead = i;
                        u.ts = v.ts;
                        u.dist = v.dist + 1;
                        set_active(j);
                    } else if (u.sink) {
                        break;
                    } else if (u.ts <= v.ts && u.dist > v.dist) {
                        u.parent = a ^ 1;
                        u.phead = i;
                        u.ts = v.ts;
                        u.dist = v.dist + 1;
                    }
                }
            } else {
                for (a = v.first; a >= 0; a = arcs_[a].next) {
                    if (!arcs_[a ^ 1].r) continue;
                    int j = arcs_[a].head;
                    Node &u = nodes_[j];
                    if (u.parent == NONE) {
                        u.sink = 1;
                        u.parent = a ^ 1;
                        u.phead = i;
                        u.ts = v.ts;
                        u.dist = v.dist + 1;
                        set_active(j);
                    } else if (!u.sink) {
                        a = a ^ 1;
                        break;
                    } else if (u.ts <= v.ts && u.dist > v.dist) {
                        u.parent = a ^ 1;
                        u.phead = i;
                        u.ts = v.ts;
                        u.dist = v.dist + 1;
                    }
                }
            }
            time_++;
            if (a >= 0) {
                nodes_[i].next = i;
                cur = i;
                augment(a);
                while (orph_head_ < orph_.size()) {
                    int j = orph_[orph_head_++];
                    if (nodes_[j].sink) process_orphan<1>(j);
                    else process_orphan<0>(j);
                }
                orph_.clear();
                orph_head_ = 0;
            } else {
                cur = -1;
            }
        }
        return flow_;
    }

    /* after run(): 1 when node i ends on the source side (free nodes count as the sink side) */
    int is_source(int i) const { return nodes_[i].parent != NONE && !nodes_[i].sink; }

  private:
    enum { NONE = -1, TERMINAL = -2, ORPHAN = -3 };
    static const int INF_D = 1 << 30;
    struct Node {
        int first = -1, parent = -1, next = -1, ts = 0, dist = 0;
        int phead = -1;   /* arcs_[parent].head while parent is an arc: one load less per step up a tree */
        cap_t tr = 0;
        int sink = 0;
    };
    struct Arc {
        int head, next;
        cap_t r;
    };
    std::vector<Node> nodes_;
    std::vector<Arc> arcs_;
    std::vector<int> orph_, path_;
    size_t orph_head_ = 0;
    int qf_[2], ql_[2];
    int time_ = 0;
    int64_t flow_ = 0;

    void set_active(int i)
    {
        if (nodes_[i].next < 0) {
            if (ql_[1] >= 0) nodes_[ql_[1]].next = i;
            else qf_[1] = i;
            ql_[1] = i;
            nodes_[i].next = i;
        }
    }
    int next_active()
    {
        for (;;) {
            int i = qf_[0];
            if (i < 0) {
                qf_[0] = i = qf_[1];
                ql_[0] = ql_[1];
                qf_[1] = ql_[1] = -1;
                if (i < 0) return -1;
            }
            if (nodes_[i].next == i) qf_[0] = ql_[0] = -1;
            else qf_[0] = nodes_[i].next;
            nodes_[i].next = -1;
            if (nodes_[i].parent != NONE) return i;
        }
    }
    void orphan_front(int i)
    {
        nodes_[i].parent = ORPHAN;
        /* orphans are processed in order; "front" and "rear" only change the order, not the result
         * of the cut, so both append (FIFO) */
        orph_.push_back(i);
    }
    void augment(int mid)
    {
        /* one walk up each tree collects the path (node, parent arc); the push then runs over the buffer */
        cap_t b = arcs_[mid].r;
        int i, a2;
        path_.clear();
        for (i = arcs_[mid ^ 1].head;; i = nodes_[i].phead) {
            a2 = nodes_[i].parent;
            if (a2 == TERMINAL) break;
            path_.push_back(i);
            path_.push_back(a2);
            if (b > arcs_[a2 ^ 1].r) b = arcs_[a2 ^ 1].r;
        }
        const int is = i;
        const size_t ns = path_.size();
        if (b > nodes_[i].tr) b = nodes_[i].tr;
        for (i = arcs_[mid].head;; i = nodes_[i].phead) {
            a2 = nodes_[i].parent;
            if (a2 == TERMINAL) break;
            path_.push_back(i);
            path_.push_back(a2);
            if (b > arcs_[a2].r) b = arcs_[a2].r;
        }
        const int it = i;
        if (b > -nodes_[i].tr) b = -nodes_[i].tr;

        arcs_[mid ^ 1].r += b;
        arcs_[mid].r -= b;
        for (size_t k = 0; k < ns; k += 2) {
            i = path_[k];
            a2 = path_[k + 1];
            arcs_[a2].r += b;
            arcs_[a2 ^ 1].r -= b;
            if (!arcs_[a2 ^ 1].r) orphan_front(i);
        }
        nodes_[is].tr -= b;
        if (!nodes_[is].tr) orphan_front(is);
        for (size_t k = ns; k < path_.size(); k += 2) {
            i = path_[k];
            a2 = path_[k + 1];
            arcs_[a2 ^ 1].r += b;
            arcs_[a2].r -= b;
            if (!arcs_[a2].r) orphan_front(i);
        }
        nodes_[it].tr += b;
        if (!nodes_[it].tr) orphan_front(it);
        flow_ += b;
    }
    /* SINK = 0: an orphan of the source tree; 1: of the sink tree */
    template <int SINK> void process_orphan(int i)
    {
        int a0_min = NONE, d_min = INF_D;
        for (int a0 = nodes_[i].first; a0 >= 0; a0 = arcs_[a0].next) {
            if (!(SINK ? arcs_[a0].r : arcs_[a0 ^ 1].r)) continue;
            int j = arcs_[a0].head;
            if (nodes_[j].sink != SINK || nodes_[j].parent == NONE) continue;
            int d = 0;
            for (;;) {
                Node &u = nodes_[j];
                if (u.ts == time_) {
                    d += u.dist;
                    break;
                }
                int a = u.parent;
                d++;
                if (a == TERMINAL) {
                    u.ts = time_;
                    u.dist = 1;
                    break;
                }
                if (a == ORPHAN) {
                    d = INF_D;
                    break;
                }
                j = u.phead;
            }
            if (d < INF_D) {
                if (d < d_min) {
                    a0_min = a0;
                    d_min = d;
                }
                for (j = arcs_[a0].head; nodes_[j].ts != time_; j = nodes_[j].phead) {
                    nodes_[j].ts = time_;
                    nodes_[j].dist = d--;
                }
            }
        }
        Node &v = nodes_[i];
        v.parent = a0_min;
        if (a0_min != NONE) {
            v.phead = arcs_[a0_min].head;
            v.ts = time_;
            v.dist = d_min + 1;
            return;
        }
        for (int a0 = v.first; a0 >= 0; a0 = arcs_[a0].next) {
            int j = arcs_[a0].head;
            Node &u = nodes_[j];
            int a = u.parent;
            if (u.sink != SINK || a == NONE) continue;
            if (SINK ? arcs_[a0].r : arcs_[a0 ^ 1].r) set_active(j);
            if (a != TERMINAL && a != ORPHAN && u.phead == i) {
                u.parent = ORPHAN;
                orph_.push_back(j);
            }
        }
    }
};

}  // namespace sharp
