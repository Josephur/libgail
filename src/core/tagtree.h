// SPDX-License-Identifier: MIT
// Tag trees (ISO/IEC 15444-1 B.10.2): the hierarchical code packet headers use for the
// first layer a code-block appears in and for its number of missing bit-planes.
// Header-only so the packet writer, which codes them while rate control measures
// candidate codestreams, keeps them inline.
#pragma once
#include <algorithm>
#include <vector>

#include "core/bitio.h"

namespace gail {

class TagTree {
public:
    static constexpr int kMaxSmallDim = 8;
    static constexpr int kMaxInlineNodes = 85;  // 8x8 + 4x4 + 2x2 + 1x1

    void init(int w, int h) {
        if (w <= kMaxSmallDim && h <= kMaxSmallDim) {
            const SmallLayout& sl = smallLayouts().at(w - 1, h - 1);
            nodes_ = inlineNodes_;
            count_ = sl.count;
            leaves_ = w * h;
            if (w == w_ && h == h_) {
                for (int i = 0; i < count_; ++i) {
                    nodes_[i].low = 0;
                    nodes_[i].known = 0;
                }
            } else {
                w_ = w;
                h_ = h;
                for (int i = 0; i < count_; ++i) {
                    nodes_[i].low = 0;
                    nodes_[i].parent = sl.parent[i];
                    nodes_[i].known = 0;
                }
            }
            return;
        }
        if (w == w_ && h == h_) {  // same shape as the last precinct band: keep the links
            for (int i = 0; i < count_; ++i) {
                nodes_[i].low = 0;
                nodes_[i].known = 0;
            }
            return;
        }
        w_ = w;
        h_ = h;
        leaves_ = w * h;
        int lw = w, lh = h;
        levels_.clear();
        int base = 0;
        while (true) {
            levels_.push_back({base, lw, lh});
            base += lw * lh;
            if (lw == 1 && lh == 1) break;
            lw = (lw + 1) / 2;
            lh = (lh + 1) / 2;
        }
        dynNodes_.assign(base, Node{});
        for (size_t l = 0; l + 1 < levels_.size(); ++l) {
            const Level& a = levels_[l];
            const Level& b = levels_[l + 1];
            for (int y = 0; y < a.h; ++y)
                for (int x = 0; x < a.w; ++x)
                    dynNodes_[a.base + y * a.w + x].parent = b.base + (y / 2) * b.w + x / 2;
        }
        nodes_ = dynNodes_.data();
        count_ = base;
    }
    void setLeaf(int i, int v) { nodes_[i].value = v; }
    void finalize() {
        // internal node = min of children
        for (int i = leaves_; i < count_; ++i) nodes_[i].value = 1 << 30;
        for (int i = 0; i < count_ - 1; ++i) {
            const int p = nodes_[i].parent;
            if (nodes_[i].value < nodes_[p].value) nodes_[p].value = nodes_[i].value;
        }
    }
    // Codes what the decoder learns about leaf's value from asking "is it < threshold?"
    // (B.10.2). Nodes are visited root first. Each node has already sent "value > n.low"
    // as n.low zeros, and its value is at least the bound reached at its parent. It
    // sends one 0 per further unit the value is known to exceed, up to the threshold,
    // and a single 1 the first time its exact value is reached below the threshold.
    template <typename BW> void encode(BW& bw, int leaf, int threshold) {
        int path[32];
        int depth = 0;
        for (int i = leaf; i >= 0; i = nodes_[i].parent) path[depth++] = i;
        int bound = 0;
        while (depth > 0) {
            Node& n = nodes_[path[--depth]];
            const int from = std::max(n.low, bound);
            const int to = std::min(n.value, threshold);
            if (to > from) bw.putZeros(to - from);
            n.low = std::max(from, to);
            if (n.low >= n.value && n.low < threshold && !n.known) {
                bw.putBit(1);
                n.known = 1;
            }
            bound = n.low;
        }
    }

    // Reads what encode() wrote for the same sequence of (leaf, threshold) calls. Returns
    // true once the leaf's value is known to be below the threshold; value(leaf) is then
    // exact. A decoding tree needs only init(): its values come from the bits.
    bool decode(BitReader& br, int leaf, int threshold) {
        int path[32];
        int depth = 0;
        for (int i = leaf; i >= 0; i = nodes_[i].parent) path[depth++] = i;
        int bound = 0;
        while (depth > 0) {
            Node& n = nodes_[path[--depth]];
            n.low = std::max(n.low, bound);
            while (!n.known && n.low < threshold) {
                if (br.getBit()) {
                    n.known = 1;
                    n.value = n.low;
                } else {
                    ++n.low;
                }
            }
            bound = n.low;
        }
        const Node& l = nodes_[leaf];
        return l.known && l.value < threshold;
    }
    int value(int leaf) const { return nodes_[leaf].value; }

private:
    struct Node {
        int value = 0, low = 0, parent = -1;
        uint8_t known = 0;
    };
    struct Level {
        int base, w, h;
    };
    struct SmallLayout {
        int count = 0;
        int16_t parent[kMaxInlineNodes];
    };
    struct SmallLayoutTable {
        SmallLayout tab[kMaxSmallDim][kMaxSmallDim];
        SmallLayoutTable() {
            for (int w = 1; w <= kMaxSmallDim; ++w) {
                for (int h = 1; h <= kMaxSmallDim; ++h) {
                    SmallLayout& sl = tab[w - 1][h - 1];
                    Level lvls[6];
                    int nl = 0, base = 0, lw = w, lh = h;
                    while (true) {
                        lvls[nl++] = {base, lw, lh};
                        base += lw * lh;
                        if (lw == 1 && lh == 1) break;
                        lw = (lw + 1) / 2;
                        lh = (lh + 1) / 2;
                    }
                    sl.count = base;
                    for (int i = 0; i < base; ++i) sl.parent[i] = -1;
                    for (int l = 0; l + 1 < nl; ++l) {
                        const Level& a = lvls[l];
                        const Level& b = lvls[l + 1];
                        for (int y = 0; y < a.h; ++y)
                            for (int x = 0; x < a.w; ++x)
                                sl.parent[a.base + y * a.w + x] = (int16_t)(b.base + (y / 2) * b.w + x / 2);
                    }
                }
            }
        }
        const SmallLayout& at(int wi, int hi) const { return tab[wi][hi]; }
    };
    static const SmallLayoutTable& smallLayouts() {
        static const SmallLayoutTable t;
        return t;
    }

    Node inlineNodes_[kMaxInlineNodes];
    std::vector<Node> dynNodes_;
    std::vector<Level> levels_;
    Node* nodes_ = inlineNodes_;
    int count_ = 0, leaves_ = 0, w_ = 0, h_ = 0;
};

}  // namespace gail
