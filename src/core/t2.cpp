// SPDX-License-Identifier: MIT
#include "core/t2.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "core/bitio.h"
#include "core/build_version.h"
#include "core/markers.h"
#include "core/progression.h"
#include "core/tagtree.h"
#include "kernels/portable.h"

namespace gail {

namespace {

int floorLog2(uint32_t v) { return FIND_MSB(v); }

template <typename BW> inline void putNumPasses(BW& bw, int n) {
    if (n == 1) bw.putBit(0);
    else if (n == 2) bw.putBits(2, 2);
    else if (n <= 5) bw.putBits(0xC | (n - 3), 4);
    else if (n <= 36) bw.putBits(0x1E0 | (n - 6), 9);
    else if (n <= 164) bw.putBits(0xFF80 | (n - 37), 16);
    else throw std::runtime_error("too many passes");
}

struct PacketWriter {
    const FrameLayout& L;
    const Tier1Frame& t1;
    const uint8_t* passes;
    TagTree incl, imsb;

    // Appends the packet to dst (if non-null); returns its size in bytes.
    template <typename BW> size_t writeImpl(int comp, int res, int prec, BW& bw, std::vector<uint8_t>* dst) {
        const Resolution& R = L.resolution(comp, res);
        const Precinct& P = R.precincts[prec];
        const Subband* bands = L.bands.data();
        const CblkInfo* info = t1.info.data();
        const uint32_t* passLen = t1.passLen.data();
        bool any = false;
        for (int k = 0; k < P.nb && !any; ++k) {
            const PrecinctBand& pb = P.bands[k];
            const Subband& b = bands[pb.band];
            for (int j = 0; j < pb.ncby && !any; ++j) {
                const uint8_t* prow = passes + b.cblkBase + (pb.cby0 + j) * b.ncbx + pb.cbx0;
                for (int i = 0; i < pb.ncbx; ++i)
                    if (prow[i]) {
                        any = true;
                        break;
                    }
            }
        }
        if (!any) {
            if (dst) dst->push_back(0);
            return 1;
        }
        bw.putBit(1);
        size_t body = 0;
        for (int k = 0; k < P.nb; ++k) {
            const PrecinctBand& pb = P.bands[k];
            if (!pb.ncbx) continue;
            const Subband& b = bands[pb.band];
            const int ncbx = pb.ncbx, ncby = pb.ncby;
            const int rowBase0 = b.cblkBase + pb.cby0 * b.ncbx + pb.cbx0;
            incl.init(ncbx, ncby);
            imsb.init(ncbx, ncby);
            for (int j = 0; j < ncby; ++j) {
                const int rowBase = rowBase0 + j * b.ncbx;
                const int leafBase = j * ncbx;
                for (int i = 0; i < ncbx; ++i) {
                    const int ci = rowBase + i;
                    incl.setLeaf(leafBase + i, passes[ci] ? 0 : 1);
                    imsb.setLeaf(leafBase + i, b.Mb - (int)info[ci].nbps);
                }
            }
            incl.finalize();
            imsb.finalize();
            for (int j = 0; j < ncby; ++j) {
                const int rowBase = rowBase0 + j * b.ncbx;
                const int leafBase = j * ncbx;
                for (int i = 0; i < ncbx; ++i) {
                    const int leaf = leafBase + i;
                    const int ci = rowBase + i;
                    incl.encode(bw, leaf, 1);
                    const int np = passes[ci];
                    if (!np) continue;
                    imsb.encode(bw, leaf, 999);
                    putNumPasses(bw, np);
                    const uint32_t len = passLen[info[ci].passBase + np - 1];
                    const int extra = floorLog2((uint32_t)np);
                    const int need = len ? floorLog2(len) + 1 : 1;
                    const int incr = std::max(0, need - (3 + extra));
                    if (incr > 0) bw.putBits(((1u << incr) - 1u) << 1, incr + 1);  // incr ones, then 0
                    else bw.putBit(0);
                    bw.putBits(len, 3 + incr + extra);
                    body += len;
                }
            }
        }
        const size_t hdr = bw.flush();
        if (dst && body > 0) {
            const uint8_t* srcData = t1.data.data();
            for (int k = 0; k < P.nb; ++k) {
                const PrecinctBand& pb = P.bands[k];
                if (!pb.ncbx) continue;
                const Subband& b = bands[pb.band];
                const int rowBase0 = b.cblkBase + pb.cby0 * b.ncbx + pb.cbx0;
                for (int j = 0; j < pb.ncby; ++j) {
                    const int rowBase = rowBase0 + j * b.ncbx;
                    for (int i = 0; i < pb.ncbx; ++i) {
                        const int ci = rowBase + i;
                        const int np = passes[ci];
                        if (!np) continue;
                        const uint32_t len = passLen[info[ci].passBase + np - 1];
                        const uint8_t* s = srcData + info[ci].dataOffset;
                        dst->insert(dst->end(), s, s + len);
                    }
                }
            }
        }
        return hdr + body;
    }

    size_t write(int comp, int res, int prec, std::vector<uint8_t>* dst) {
        if (dst) {
            BitWriter bw(dst);
            return writeImpl(comp, res, prec, bw, dst);
        }
        BitCounter bc;
        return writeImpl(comp, res, prec, bc, nullptr);
    }
};

void put16(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back((uint8_t)(x >> 8));
    v.push_back((uint8_t)x);
}
void put32(std::vector<uint8_t>& v, uint32_t x) {
    put16(v, x >> 16);
    put16(v, x & 0xFFFF);
}

void writeMainHeader(const FrameLayout& L, std::vector<uint8_t>& v, int ntp, const std::string& comment) {
    const bool fourk = L.profile == Profile::Cinema4K;
    const int nres = L.numRes();
    put16(v, marker::SOC);
    put16(v, marker::SIZ);
    put16(v, 38 + 3 * kNumComps);
    put16(v, fourk ? 4 : 3);  // Rsiz: CINEMA4K / CINEMA2K
    put32(v, L.width);
    put32(v, L.height);
    put32(v, 0);
    put32(v, 0);
    put32(v, L.width);  // one tile covering the image
    put32(v, L.height);
    put32(v, 0);
    put32(v, 0);
    put16(v, kNumComps);
    for (int c = 0; c < kNumComps; ++c) {
        v.push_back(kBitDepth - 1);
        v.push_back(1);
        v.push_back(1);
    }
    put16(v, marker::COD);
    put16(v, 12 + nres);
    v.push_back(0x01);  // Scod: user-defined precincts
    v.push_back(4);     // CPRL
    put16(v, 1);        // layers
    v.push_back(1);     // multiple component transform (ICT)
    v.push_back((uint8_t)L.levels);
    v.push_back(kCblkLog2 - 2);
    v.push_back(kCblkLog2 - 2);
    v.push_back(0);  // code-block style: no mode switches
    v.push_back(0);  // 9/7 irreversible
    for (int r = 0; r < nres; ++r) v.push_back(r == 0 ? 0x77 : 0x88);
    put16(v, marker::QCD);
    const int nb = L.bandsPerComp();
    put16(v, 3 + 2 * nb);
    v.push_back((uint8_t)((L.guardBits << 5) | 2));  // scalar expounded
    for (int i = 0; i < nb; ++i) put16(v, (uint32_t)((L.bands[i].eps << 11) | L.bands[i].mu));
    if (fourk) {
        put16(v, marker::POC);  // POC: 2K resolutions first, then the 4K resolution
        put16(v, 2 + 7 * 2);
        const int NL = L.levels;
        const uint8_t e[2][7] = {{0, 0, 0, 1, (uint8_t)NL, 3, 4}, {(uint8_t)NL, 0, 0, 1, (uint8_t)(NL + 1), 3, 4}};
        for (auto& p : e) v.insert(v.end(), p, p + 7);
    }
    put16(v, marker::COM);
    put16(v, (uint32_t)(4 + comment.size()));
    put16(v, 1);  // Rcom: Latin-1 text
    v.insert(v.end(), comment.begin(), comment.end());
    put16(v, marker::TLM);  // TLM (lengths patched later); buildCodestream relies on it being last
    put16(v, 4 + 5 * ntp);
    v.push_back(0);     // Ztlm
    v.push_back(0x50);  // Stlm: 8-bit Ttlm, 32-bit Ptlm
    for (int i = 0; i < ntp; ++i) {
        v.push_back(0);
        put32(v, 0);
    }
}

}  // namespace

const char* codestreamLabel() {
    static const std::string label = std::string("GAIL ") + buildVersion();
    return label.c_str();
}

std::string codestreamComment(const std::string& tag) {
    if (tag.size() > kMaxDeviceTagBytes) throw std::logic_error("device tag \"" + tag + "\" is too long");
    return tag.empty() ? std::string(codestreamLabel()) : codestreamLabel() + (" " + tag);
}

void buildCodestream(const FrameLayout& L, const Tier1Frame& t1, const uint8_t* passes, std::vector<uint8_t>* out,
                     CodestreamSizes* sizes, const std::string& tag) {
    const bool fourk = L.profile == Profile::Cinema4K;
    const int ntp = fourk ? 6 : 3;
    PacketWriter pw{L, t1, passes, {}, {}};

    // The sizes budget for the longest comment there can be, whichever device coded the
    // frame; the codestream carries this frame's, which is `slack` bytes shorter.
    const std::string comment = codestreamComment(tag);
    const size_t longest = std::strlen(codestreamLabel()) + 1 + kMaxDeviceTagBytes;
    const size_t slack = longest - comment.size();
    size_t hdrSize = 0;
    size_t tlmPos = 0;
    if (out) {
        out->clear();
        if (out->capacity() < 1400000) out->reserve(1400000);
        writeMainHeader(L, *out, ntp, comment);
        hdrSize = out->size();
        tlmPos = hdrSize - 5 * ntp;
    } else {
        // SOC(2) + SIZ(2+38+3*3) + COD(2+12+nres) + QCD(2+3+2*nb) + [POC(2+2+14)] + COM(2+4+len) + TLM(2+4+5*ntp)
        hdrSize = 2 + (2 + 38 + 3 * kNumComps) + (2 + 12 + (size_t)L.numRes()) +
                  (2 + 3 + 2 * (size_t)L.bandsPerComp()) + (fourk ? 18 : 0) + (2 + 4 + comment.size()) +
                  (2 + 4 + 5 * (size_t)ntp);
    }

    ProgressionVolume vols[2];
    const int npoc = progressionVolumes(L, vols);
    CodestreamSizes sz;
    sz.numTileParts = ntp;
    size_t total = hdrSize + slack;
    for (int pi = 0; pi < npoc; ++pi) {
        for (int c = 0; c < kNumComps; ++c) {
            const int tp = pi * 3 + c;
            size_t sotPos = 0;
            if (out) {
                sotPos = out->size();
                put16(*out, marker::SOT);
                put16(*out, 10);
                put16(*out, 0);
                put32(*out, 0);  // Psot patched below
                out->push_back((uint8_t)tp);
                out->push_back((uint8_t)ntp);
                put16(*out, marker::SOD);
            }
            size_t tpBytes = 14;  // SOT (12) + SOD (2)
            forEachPacket(L, vols[pi], c, [&](int r, int prec) { tpBytes += pw.write(c, r, prec, out); });
            if (out) {
                const uint32_t psot = (uint32_t)(out->size() - sotPos);
                if (psot != tpBytes) throw std::logic_error("tile-part size mismatch");
                for (int b = 0; b < 4; ++b) (*out)[sotPos + 6 + b] = (uint8_t)(psot >> (24 - 8 * b));
                for (int b = 0; b < 4; ++b) (*out)[tlmPos + 5 * tp + 1 + b] = (uint8_t)(psot >> (24 - 8 * b));
            }
            sz.tilePart[tp] = tpBytes;
            sz.comp[c] += tpBytes;
            total += tpBytes;
        }
    }
    total += 2;
    if (out) put16(*out, marker::EOC);
    sz.total = total;
    if (out && out->size() + slack != total) throw std::logic_error("codestream size mismatch");
    if (sizes) *sizes = sz;
}

size_t emptyCodestreamBytes(const FrameLayout& L) {
    // A Tier-1 result with no passes anywhere: the packet writer never touches the (empty)
    // pass tables or data, it only writes the empty-packet bytes.
    Tier1Frame t1;
    t1.info.assign((size_t)L.numCblks(), CblkInfo{});
    const std::vector<uint8_t> passes((size_t)L.numCblks(), 0);
    CodestreamSizes sz;
    buildCodestream(L, t1, passes.data(), nullptr, &sz);
    return sz.total;
}

}  // namespace gail
