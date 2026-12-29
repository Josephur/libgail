// SPDX-License-Identifier: MIT
#include "core/rate_control.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "core/t1_ref.h"

namespace gail {

RateLimits dciLimits(double fps, double maxMbps, double compMbps) {
    // Stay strictly below the limits (libdcp flags size > rint(Mbps*1e6/(8*fps))). A budget
    // smaller than that margin, or a non-positive rate or frame rate, gives 0 rather than
    // wrapping the size_t around (which would switch the limit off): such a budget cannot be
    // met, and the callers compare it with emptyCodestreamBytes() before encoding.
    auto budget = [fps](double mbps) {
        const double b = std::floor(mbps * 1e6 / (8.0 * fps)) - 16;
        // 0 for NaN and for the infinity a zero frame rate gives (converting that to an
        // integer is undefined: x86 and arm64 disagree on it)
        return std::isfinite(b) && b > 0 ? (size_t)b : (size_t)0;
    };
    RateLimits l;
    l.maxTotal = budget(maxMbps);
    l.maxComp = budget(compMbps);
    return l;
}

namespace {

struct Hull {
    std::vector<uint32_t> start;   // per code-block offset into the arrays below
    std::vector<uint8_t> passes;   // passes at each hull point
    std::vector<uint32_t> rate;
    std::vector<double> slope;
    std::vector<double> dgain;     // distortion reduction from the previous hull point
    double minSlope = INFINITY;
    double maxSlope = 0.0;
};

// 2048-entry linear-interpolated log2(1 + m) for m in [0, 1): max error < 2e-8,
// >40,000x finer than the 1/1024-octave histogram bin width.
inline double fastLog2(double x) {
    static const struct Tab {
        double v[2049];
        Tab() {
            for (int i = 0; i <= 2048; ++i) v[i] = std::log2(1.0 + (double)i / 2048.0);
        }
    } tab;
    uint64_t u;
    std::memcpy(&u, &x, sizeof u);
    const int exp = (int)((u >> 52) & 0x7FFu) - 1023;
    if (exp == -1023) return std::log2(x);  // subnormal fallback
    const uint32_t idx = (uint32_t)((u >> 41) & 0x7FFu);
    const double frac = (double)(u & ((1ull << 41) - 1)) * (1.0 / (double)(1ull << 41));
    return (double)exp + tab.v[idx] + frac * (tab.v[idx + 1] - tab.v[idx]);
}

void buildHull(const FrameLayout& L, const Tier1Frame& t1, Hull& H) {
    const int n = L.numCblks();
    H.start.resize((size_t)n + 1);
    H.passes.clear();
    H.rate.clear();
    H.slope.clear();
    H.dgain.clear();
    if (H.passes.capacity() < (size_t)n * 4) {
        H.passes.reserve((size_t)n * 4);
        H.rate.reserve((size_t)n * 4);
        H.slope.reserve((size_t)n * 4);
        H.dgain.reserve((size_t)n * 4);
    }
    double minSlope = INFINITY, maxSlope = 0.0;
    const CblkInfo* info = t1.info.data();
    const uint32_t* passLen = t1.passLen.data();
    const int32_t* passDist = t1.passDist.data();
    uint32_t R[kMaxPasses + 1];
    double D[kMaxPasses + 1];
    double S[kMaxPasses + 1];
    uint8_t pk[kMaxPasses + 1];

    for (const Subband& b : L.bands) {
        const double scale = (double)b.delta * b.delta * b.weight;
        const int iEnd = b.cblkBase + b.ncbx * b.ncby;
        for (int i = b.cblkBase; i < iEnd; ++i) {
            H.start[i] = (uint32_t)H.passes.size();
            const CblkInfo& ci = info[i];
            const int np = (int)ci.numPasses;
            if (np == 0) continue;
            const uint32_t* pLen = passLen + ci.passBase;
            const int32_t* pDist = passDist + ci.passBase;
            R[0] = 0;
            D[0] = 0.0;
            S[0] = INFINITY;
            pk[0] = 0;
            int sz = 1;
            double acc = 0.0;
            // Exact power-of-2 plane scale: matches passPlaneScale(nbps, k) bit-for-bit
            // (k = 0 -> nbps-1; k = 1..3 -> nbps-2; k = 4..6 -> nbps-3; ...).
            double pScale = (double)(1ull << (2 * ((int)ci.nbps - 1))) * (1.0 / 4096.0);
            int remInPlane = 1;
            for (int k = 0; k < np; ++k) {
                acc += (double)pDist[k] * pScale * scale;
                if (--remInPlane == 0) {
                    pScale *= 0.25;
                    remInPlane = 3;
                }
                const uint32_t r = pLen[k];
                if (acc <= D[sz - 1]) continue;
                double sNew = 0.0;
                while (sz >= 2) {
                    const int m = sz - 1;
                    sNew = r == R[m] ? INFINITY : (acc - D[m]) / (double)(r - R[m]);
                    if (sNew >= S[m]) {
                        --sz;
                    } else {
                        break;
                    }
                }
                R[sz] = r;
                D[sz] = acc;
                S[sz] = sz >= 2 ? sNew : (r == 0 ? INFINITY : acc / (double)r);
                pk[sz] = (uint8_t)(k + 1);
                ++sz;
            }
            for (int m = 1; m < sz; ++m) {
                const double sl = S[m];
                H.passes.push_back(pk[m]);
                H.rate.push_back(R[m]);
                H.slope.push_back(sl);
                H.dgain.push_back(D[m] - D[m - 1]);
                if (std::isfinite(sl) && sl > 0.0) {
                    if (sl > maxSlope) maxSlope = sl;
                    if (sl < minSlope) minSlope = sl;
                }
            }
        }
    }
    H.start[n] = (uint32_t)H.passes.size();
    H.minSlope = minSlope;
    H.maxSlope = maxSlope;
}

void select(const FrameLayout& L, const Hull& H, const double lambda[3], std::vector<uint8_t>& passes, int compMask) {
    const uint32_t* start = H.start.data();
    const double* slope = H.slope.data();
    const uint8_t* hp = H.passes.data();
    uint8_t* out = passes.data();
    for (const Subband& b : L.bands) {
        if (!(compMask & (1 << b.comp))) continue;
        const double lam = lambda[b.comp];
        const int iEnd = b.cblkBase + b.ncbx * b.ncby;
        for (int i = b.cblkBase; i < iEnd; ++i) {
            uint8_t np = 0;
            const uint32_t h1 = start[i + 1];
            for (uint32_t h = start[i]; h < h1; ++h) {
                if (slope[h] < lam) break;
                np = hp[h];
            }
            out[i] = np;
        }
    }
}

}  // namespace

// Fast size model: data bytes come straight from the convex hulls; packet-header bytes
// are modeled as (calibrated header bytes) + beta * (change in included blocks) and
// re-calibrated against an exact Tier-2 measurement after each search. A handful of
// exact measurements replaces a full bisection of exact ones; the result is always
// verified exactly before it is returned.
namespace {
struct FastEval {
    double data[3] = {0, 0, 0};
    double incl[3] = {0, 0, 0};
};

// Hull points binned by log2(slope): data(l) and included-block counts become prefix
// sums, so the model costs O(1) per evaluation (resolution 1/1024 octave).
class SlopeHistogram {
public:
    void build(const FrameLayout& L, const Hull& H, double loLog, double hiLog) {
        lo_ = loLog;
        nb_ = std::max(16, (int)std::ceil((hiLog - loLog) * kPerOctave) + 2);
        for (int c = 0; c < 3; ++c) {
            rate_[c].assign((size_t)nb_ + 1, 0u);
            incl_[c].assign((size_t)nb_ + 1, 0u);
        }
        const uint32_t* start = H.start.data();
        const uint32_t* rate = H.rate.data();
        const double* slope = H.slope.data();
        for (const Subband& b : L.bands) {
            uint32_t* rBin = rate_[b.comp].data();
            uint32_t* iBin = incl_[b.comp].data();
            const int iEnd = b.cblkBase + b.ncbx * b.ncby;
            for (int i = b.cblkBase; i < iEnd; ++i) {
                const uint32_t h0 = start[i], h1 = start[i + 1];
                uint32_t prev = 0;
                for (uint32_t h = h0; h < h1; ++h) {
                    const int binIdx = bin(slope[h]);
                    const uint32_t r = rate[h];
                    rBin[binIdx] += r - prev;
                    if (h == h0) iBin[binIdx] += 1u;
                    prev = r;
                }
            }
        }
        // suffix sums: totals over all points with bin >= b (slope >= bin start)
        for (int c = 0; c < 3; ++c) {
            uint32_t* rBin = rate_[c].data();
            uint32_t* iBin = incl_[c].data();
            for (int b = nb_ - 1; b >= 0; --b) {
                rBin[b] += rBin[b + 1];
                iBin[b] += iBin[b + 1];
            }
        }
    }
    FastEval eval(const double lam[3]) const {
        FastEval f;
        for (int c = 0; c < 3; ++c) {
            const int b = lam[c] <= 0 ? 0 : std::min(nb_, bin(lam[c]));
            f.data[c] = (double)rate_[c][b];
            f.incl[c] = (double)incl_[c][b];
        }
        return f;
    }

private:
    static constexpr double kPerOctave = 1024;
    int bin(double slope) const {
        if (!std::isfinite(slope)) return nb_ - 1;
        const int b = (int)std::floor((fastLog2(slope) - lo_) * kPerOctave);
        return std::clamp(b, 0, nb_ - 1);
    }
    double lo_ = 0.0;
    int nb_ = 0;
    std::vector<uint32_t> rate_[3], incl_[3];
};

struct RateScratch {
    Hull hull;
    SlopeHistogram hist;
};
thread_local RateScratch g_rateScratch;

}  // namespace

RateResult allocateRate(const FrameLayout& L, const Tier1Frame& t1, const RateLimits& lim) {
    Hull& H = g_rateScratch.hull;
    SlopeHistogram& hist = g_rateScratch.hist;
    buildHull(L, t1, H);
    RateResult res;
    res.passes.assign(L.numCblks(), 0);
    double lam[3] = {0, 0, 0};

    auto measure = [&](const double l[3]) {
        select(L, H, l, res.passes, 7);
        buildCodestream(L, t1, res.passes.data(), nullptr, &res.sizes);
        ++res.iterations;
        return res.sizes;
    };

    double maxSlope = H.maxSlope, minSlope = H.minSlope;
    if (maxSlope == 0) maxSlope = minSlope = 1;
    const double loBound = std::log2(minSlope) - 1, hiBound = std::log2(maxSlope) + 1;
    hist.build(L, H, loBound, hiBound);

    // Header model, per component: hdr(l) ~ hdrCal + beta * (incl(l) - inclCal)
    double hdrCal[3] = {0, 0, 0}, inclCal[3] = {0, 0, 0}, beta[3] = {3.0, 3.0, 3.0};
    double fixedOverhead = 0.0;
    auto calibrate = [&](const double l[3], const CodestreamSizes& ex) {
        FastEval f = hist.eval(l);
        fixedOverhead = (double)(ex.total - ex.comp[0] - ex.comp[1] - ex.comp[2]);
        for (int c = 0; c < 3; ++c) {
            hdrCal[c] = (double)ex.comp[c] - f.data[c];
            inclCal[c] = f.incl[c];
            beta[c] = f.incl[c] > 0 ? std::max(1.0, std::min(8.0, hdrCal[c] / f.incl[c])) : 3.0;
        }
    };
    auto model = [&](const double l[3], double comp[3]) {
        FastEval f = hist.eval(l);
        double tot = fixedOverhead;
        for (int c = 0; c < 3; ++c) {
            comp[c] = f.data[c] + hdrCal[c] + beta[c] * (f.incl[c] - inclCal[c]);
            tot += comp[c];
        }
        return tot;
    };
    // Smallest threshold (log2) for which pred(l) holds, by bisection on the model.
    auto search = [&](auto pred, double lo, double hi) {
        for (int it = 0; it < 48 && hi - lo > 1e-5; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (pred(mid)) hi = mid;
            else lo = mid;
        }
        return hi;
    };

    const FastEval f0 = hist.eval(lam);
    const double rawTotal = f0.data[0] + f0.data[1] + f0.data[2];
    CodestreamSizes sz;
    bool needTotalTrim = false;
    if (rawTotal > (double)lim.maxTotal) {
        // Raw codeword bytes alone exceed the budget: skip the un-truncated Tier-2
        // measurement and jump straight to the first model-predicted lambda.
        fixedOverhead = 256.0;
        for (int c = 0; c < 3; ++c) {
            inclCal[c] = f0.incl[c];
            beta[c] = 3.0;
            hdrCal[c] = 3.0 * f0.incl[c];
        }
        needTotalTrim = true;
    } else {
        sz = measure(lam);
        needTotalTrim = sz.total > lim.maxTotal;
        if (needTotalTrim) calibrate(lam, sz);
    }

    if (needTotalTrim) {
        double target = (double)lim.maxTotal;
        for (int round = 0; round < 6; ++round) {
            const double lg = search(
                [&](double m) {
                    const double l = std::exp2(m), ll[3] = {l, l, l};
                    double comp[3];
                    return model(ll, comp) <= target;
                },
                loBound, hiBound);
            lam[0] = lam[1] = lam[2] = std::exp2(lg);
            sz = measure(lam);
            if (sz.total <= lim.maxTotal && sz.total + lim.maxTotal / 500 >= lim.maxTotal) break;
            calibrate(lam, sz);
        }
        // guarantee: nudge upwards until the exact size fits. Past the steepest finite slope
        // every pass that a threshold can drop is gone and the size cannot shrink any
        // further, so stop there instead of spinning (the frame budget is then below the
        // header size, which the callers rule out with emptyCodestreamBytes()).
        while (sz.total > lim.maxTotal && lam[0] <= maxSlope) {
            for (double& l : lam) l = l > 0 ? l * 1.002 : minSlope;
            sz = measure(lam);
        }
    }

    // Per-component cap: raise that component's threshold until it fits.
    for (int c = 0; c < kNumComps; ++c) {
        if (sz.comp[c] <= lim.maxComp) continue;
        calibrate(lam, sz);
        for (int round = 0; round < 6; ++round) {
            const double lg = search(
                [&](double m) {
                    double ll[3] = {lam[0], lam[1], lam[2]};
                    ll[c] = std::exp2(m);
                    double comp[3];
                    model(ll, comp);
                    return comp[c] <= (double)lim.maxComp;
                },
                std::log2(std::max(lam[c], minSlope)), hiBound);
            lam[c] = std::exp2(lg);
            sz = measure(lam);
            if (sz.comp[c] <= lim.maxComp && sz.comp[c] + lim.maxComp / 500 >= lim.maxComp) break;
            calibrate(lam, sz);
        }
        while (sz.comp[c] > lim.maxComp && lam[c] <= maxSlope) {  // see above
            lam[c] = lam[c] > 0 ? lam[c] * 1.002 : minSlope;
            sz = measure(lam);
        }
    }
    res.lambda = std::max({lam[0], lam[1], lam[2]});
    for (int c = 0; c < 3; ++c) res.lambdaComp[c] = lam[c];

    // Remaining distortion estimate (sum of excluded gains).
    double dist = 0;
    const uint32_t* start = H.start.data();
    const uint8_t* hp = H.passes.data();
    const double* dg = H.dgain.data();
    const uint8_t* sel = res.passes.data();
    for (int i = 0; i < L.numCblks(); ++i) {
        const uint8_t sp = sel[i];
        const uint32_t h1 = start[i + 1];
        for (uint32_t h = start[i]; h < h1; ++h)
            if (hp[h] > sp) dist += dg[h];
    }
    res.distortion = dist;
    res.sizes = sz;
    return res;
}

}  // namespace gail
