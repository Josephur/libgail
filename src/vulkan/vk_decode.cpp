// SPDX-License-Identifier: MIT
// Vulkan decode slot (see core/decode_backend.h). The host has located every code-block's
// bytes; here the frame's codestream and a table of block descriptors are uploaded (or read
// directly on unified memory), one invocation decodes each block into its place in the
// wavelet planes, and the inverse wavelet and inverse color transform turn those into the
// picture. Each slot owns its own descriptor pool and queue so slots overlap on the GPU.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/decode_backend.h"
#include "core/t1_dec_tables.h"
#include "dec_color_spv.h"
#include "dec_idwt_cols_spv.h"
#include "dec_idwt_rows_spv.h"
#include "dec_t1_spv.h"
#include "vulkan/vk_device.h"

namespace gail {

namespace {

enum DecodePipe { D_T1, D_ROWS, D_COLS, D_COLOR };

// Push-constant blocks (must match the GLSL declarations).
struct PcT1 {
    uint32_t nbytes, ndesc, planeWords, stride;
};
struct PcIdwt {
    uint32_t stride, planeSize, w, h;
};
struct PcColorOut {
    uint32_t stride, planeSize, w, h, shift;
};

// One code-block as dec_t1.comp sees it (6 words).
struct BlockDesc {
    uint32_t off, len;
    uint32_t geom;  // (w - 1) | (h - 1) << 5 | orient << 10 | nbps << 12 | passes << 18
    uint32_t dst;   // index of its top-left sample in the planes; kNoBlock: an empty slot
    float halfStep;
    uint32_t pad;
};
constexpr uint32_t kNoBlock = 0xFFFFFFFFu;

enum { TS_START, TS_T1, TS_DWT, TS_END, TS_COUNT };

double msSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

class VulkanDecoderSlot : public DecoderSlot {
public:
    VulkanDecoderSlot(VulkanDevice& d, const FrameLayout& L, const DecodeSettings& s) : d_(d), L_(L), s_(s) {
        try {
            init();
        } catch (...) {
            release();
            throw;
        }
    }
    ~VulkanDecoderSlot() override { release(); }

    void decode(const FrameLayout& frame, const uint8_t* data, size_t size, const std::vector<CblkCode>& blocks, void* dst,
                ptrdiff_t strideBytes, DecodeTimings* tm) override {
        if (!sameGeometry(frame, L_) || (int)blocks.size() != L_.numCblks())
            throw std::logic_error("frame does not match the layout the slot was made for");
        if (size > 0xFFFFFFFFu) throw std::runtime_error("codestream too large");
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t W = (uint32_t)L_.width, H = (uint32_t)L_.height, npix = W * H;

        // The coded blocks, longest first, packed into subgroups of 32 by a byte budget: a
        // subgroup runs as long as its longest invocation, so a long block gets one to
        // itself and short ones share. Slots left over are marked empty.
        order_.clear();
        for (int i : wanted_)
            if (blocks[i].passes && (size_t)blocks[i].offset + blocks[i].len <= size) order_.push_back(i);
        std::sort(order_.begin(), order_.end(), [&](int a, int b) { return blocks[a].len > blocks[b].len; });
        descsTmp_.clear();
        uint32_t inGroup = 0, groupBytes = 0;
        const BlockDesc empty{0, 0, 0, kNoBlock, 0.f, 0};
        for (int i : order_) {
            const CblkCode& c = blocks[i];
            if (inGroup && (inGroup == 32 || groupBytes + c.len > budget_)) {
                for (; inGroup < 32; ++inGroup) descsTmp_.push_back(empty);
                inGroup = 0;
                groupBytes = 0;
            }
            const CodeBlock& cb = L_.cblks[i];
            const Subband& b = frame.bands[cb.band];
            BlockDesc d;
            d.off = c.offset;
            d.len = c.len;
            d.geom = (uint32_t)(cb.w - 1) | ((uint32_t)(cb.h - 1) << 5) | ((uint32_t)b.orient << 10) | ((uint32_t)c.nbps << 12) |
                     ((uint32_t)c.passes << 18);
            d.dst = (uint32_t)b.comp * npix + (uint32_t)(b.py0 + cb.y0) * W + (uint32_t)(b.px0 + cb.x0);
            d.halfStep = 0.5f * b.delta;
            d.pad = 0;
            descsTmp_.push_back(d);
            ++inGroup;
            groupBytes += c.len;
        }
        const uint32_t n = (uint32_t)descsTmp_.size();
        ensureInput(size, n);
        if (n) std::memcpy(hostDescs_.map, descsTmp_.data(), (size_t)n * sizeof(BlockDesc));
        std::memcpy(hostBytes_.map, data, size);

        const bool tapWavelet = tm && tm->wavelet;
        begin();
        if (queries_) vkCmdResetQueryPool(cmd_, queries_, 0, TS_COUNT);
        stamp(TS_START);
        if (!d_.umaInput_) {
            VkBufferCopy cBytes{0, 0, (VkDeviceSize)((size + 3) & ~(size_t)3)};
            vkCmdCopyBuffer(cmd_, hostBytes_.buf, bytes_.buf, 1, &cBytes);
            if (n) {
                VkBufferCopy cDescs{0, 0, (VkDeviceSize)n * sizeof(BlockDesc)};
                vkCmdCopyBuffer(cmd_, hostDescs_.buf, descs_.buf, 1, &cDescs);
            }
        }
        vkCmdFillBuffer(cmd_, planesA_.buf, 0, (VkDeviceSize)npix * 12, 0);
        barrier();
        if (n) {
            const PcT1 pc{(uint32_t)size, n, npix * 3, W};
            dispatch(D_T1, dsT1_, pc, (n + 63) / 64);
            barrier();
        }
        stamp(TS_T1);
        if (tapWavelet) {  // tests: the dequantized coefficients, before the wavelet
            submitAndWait();
            for (int c = 0; c < 3; ++c) {
                tm->wavelet[c].resize(npix);
                readBack(planesA_, (VkDeviceSize)c * npix * 4, tm->wavelet[c].data(), (size_t)npix * 4);
            }
            begin();
        }
        for (int l = L_.levels; l > s_.reduce; --l) {
            const uint32_t w = (uint32_t)ws_[l - 1], h = (uint32_t)hs_[l - 1];
            const PcIdwt r{W, npix, w, h};
            dispatch(D_ROWS, dsAtoB_, r, h, 3);
            barrier();
            const PcIdwt k{W, npix, w, h};
            dispatch(D_COLS, dsBtoA_, k, (w + 31) / 32, (h + 63) / 64, 3);
            barrier();
        }
        if (!tapWavelet) stamp(TS_DWT);
        const PcColorOut pc{W, npix, (uint32_t)outW_, (uint32_t)outH_, s_.highBits ? 4u : 0u};
        dispatch(D_COLOR, dsColor_, pc, ((uint32_t)outW_ + 255) / 256, (uint32_t)outH_);
        const size_t outBytes = (size_t)outW_ * outH_ * 6;
        if (!d_.umaInput_) {
            barrier();
            VkBufferCopy cOut{0, 0, (VkDeviceSize)outBytes};
            vkCmdCopyBuffer(cmd_, out_.buf, hostOut_.buf, 1, &cOut);
        }
        VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
        if (!tapWavelet) stamp(TS_END);
        submitAndWait();

        const size_t rowBytes = (size_t)outW_ * 6;
        if (strideBytes == (ptrdiff_t)rowBytes) {
            std::memcpy(dst, hostOut_.map, outBytes);
        } else {
            for (int y = 0; y < outH_; ++y)
                std::memcpy((uint8_t*)dst + (ptrdiff_t)y * strideBytes, (uint8_t*)hostOut_.map + (size_t)y * rowBytes, rowBytes);
        }
        if (tm) {
            tm->total = msSince(t0);
            tm->t1 = tm->dwt = tm->color = 0.0;
            uint64_t ts[TS_COUNT];
            double d[TS_COUNT - 1];
            if (queries_ && !tapWavelet &&
                vkGetQueryPoolResults(d_.dev_, queries_, 0, TS_COUNT, sizeof ts, ts, 8,
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
                d_.readTimestamps(ts, TS_COUNT, tm->total, d)) {
                tm->t1 = d[0];
                tm->dwt = d[1];
                tm->color = d[2];
            }
        }
    }

private:
    void init() {
        if (s_.reduce < 0 || s_.reduce > L_.levels) throw std::runtime_error("more resolution levels left out than the stream has");
        for (int p = 0; p < VulkanDevice::kDecodePipes; ++p) d_.decodePipe(p);
        const uint32_t qi = d_.nextQueue_.fetch_add(1);
        queue_ = &d_.queues_[qi % d_.queues_.size()];
        // Bytes a subgroup of code-blocks may hold between them (see decode()).
        // GAIL_VK_DECODE_PACK overrides.
        if (const char* v = std::getenv("GAIL_VK_DECODE_PACK")) budget_ = (uint32_t)std::max(1, std::atoi(v));
        ws_.resize(L_.levels + 1);
        hs_.resize(L_.levels + 1);
        ws_[0] = L_.width;
        hs_[0] = L_.height;
        for (int l = 1; l <= L_.levels; ++l) {
            ws_[l] = (ws_[l - 1] + 1) / 2;
            hs_[l] = (hs_[l - 1] + 1) / 2;
        }
        decodedSize(L_, s_.reduce, outW_, outH_);
        for (int i = 0; i < L_.numCblks(); ++i)
            if (L_.bands[L_.cblks[i].band].res <= L_.levels - s_.reduce) wanted_.push_back(i);
        const size_t npix = (size_t)L_.width * L_.height;
        const size_t outBytes = (size_t)outW_ * outH_ * 6;
        const uint32_t qFam = queue_->family;
        planesA_ = d_.createBuffer(npix * 12, 0, kDevLocal, 0, true, qFam);
        planesB_ = d_.createBuffer(npix * 12, 0, kDevLocal, 0, true, qFam);
        if (d_.umaInput_) {
            hostOut_ = d_.createBuffer(outBytes + 64, 0, kDevLocal | kHostCached, kDevLocal | kHostCoherent, true, qFam);
        } else {
            out_ = d_.createBuffer(outBytes + 64, 0, kDevLocal, 0, true, qFam);
            hostOut_ = d_.createBuffer(outBytes + 64, 0, kHostCached, kHostCoherent, false, qFam);
        }
        tables_ = d_.createBuffer(kT1dZcSize + kT1dScSize, 0, kDevLocal, 0, true, qFam);

        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = qFam;
        VKCHECK(vkCreateCommandPool(d_.dev_, &pci, nullptr, &pool_));
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool_;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VKCHECK(vkAllocateCommandBuffers(d_.dev_, &cai, &cmd_));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VKCHECK(vkCreateFence(d_.dev_, &fci, nullptr, &fence_));
        if (d_.timestamps_) {
            VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = TS_COUNT;
            VKCHECK(vkCreateQueryPool(d_.dev_, &qpci, nullptr, &queries_));
        }

        descPool_ = d_.createDescriptorPool(4, 10);
        dsT1_ = d_.allocSet(descPool_, 4);
        dsAtoB_ = d_.makeSet(descPool_, {&planesA_, &planesB_});
        dsBtoA_ = d_.makeSet(descPool_, {&planesB_, &planesA_});
        dsColor_ = d_.makeSet(descPool_, {&planesA_, d_.umaInput_ ? &hostOut_ : &out_});

        // A DCI frame is at most 250 Mbit/s over 24 frames (~1.3 MB); pre-size descriptors
        // for that plus subgroup padding so normal frames never reallocate during decode().
        const size_t padSlots = ((size_t)(1500000u / budget_) + 2u) * 32u;
        const size_t initDescs = std::min((size_t)wanted_.size() * 32u + 32u, (size_t)wanted_.size() + padSlots);
        ensureInput(1500000, initDescs);

        // The context tables go to the device once, through the input staging buffer
        uint8_t* t = (uint8_t*)hostBytes_.map;
        buildT1DecodeTables(t, t + kT1dZcSize);
        begin();
        VkBufferCopy c{0, 0, kT1dZcSize + kT1dScSize};
        vkCmdCopyBuffer(cmd_, hostBytes_.buf, tables_.buf, 1, &c);
        submitAndWait();
    }

    // Room for a frame of `bytes` and `ndesc` descriptors, on the host and on the device.
    void ensureInput(size_t bytes, size_t ndesc) {
        const bool growBytes = bytes > capBytes_;
        const bool growDescs = ndesc > capDescs_;
        if (!growBytes && !growDescs) return;
        if (hostBytes_.buf || bytes_.buf || hostDescs_.buf || descs_.buf) waitIdle();
        const uint32_t qFam = queue_->family;
        if (growBytes) {
            d_.destroy(hostBytes_);
            d_.destroy(bytes_);
            capBytes_ = 0;
            size_t cap = (bytes + bytes / 2 + 3) & ~(size_t)3;
            const size_t maxCap = (size_t)d_.maxStorageBufferRange_ & ~(size_t)3;
            if (bytes <= maxCap && cap > maxCap) cap = maxCap;
            if (d_.umaInput_) {
                hostBytes_ = d_.createBuffer(cap, 0, kDevLocal | kHostCached, kDevLocal | kHostCoherent, true, qFam);
            } else {
                hostBytes_ = d_.createBuffer(cap, 0, kHostCoherent, 0, false, qFam);
                bytes_ = d_.createBuffer(cap, 0, kDevLocal, 0, true, qFam);
            }
            capBytes_ = cap;
        }
        if (growDescs) {
            d_.destroy(hostDescs_);
            d_.destroy(descs_);
            capDescs_ = 0;
            size_t cap = ndesc + ndesc / 2;
            const size_t maxDescs = (size_t)d_.maxStorageBufferRange_ / sizeof(BlockDesc);
            if (ndesc <= maxDescs && cap > maxDescs) cap = maxDescs;
            if (d_.umaInput_) {
                hostDescs_ = d_.createBuffer(cap * sizeof(BlockDesc), 0, kDevLocal | kHostCached, kDevLocal | kHostCoherent,
                                             true, qFam);
            } else {
                hostDescs_ = d_.createBuffer(cap * sizeof(BlockDesc), 0, kHostCoherent, 0, false, qFam);
                descs_ = d_.createBuffer(cap * sizeof(BlockDesc), 0, kDevLocal, 0, true, qFam);
            }
            capDescs_ = cap;
        }
        const Buffer& bBuf = d_.umaInput_ ? hostBytes_ : bytes_;
        const Buffer& dBuf = d_.umaInput_ ? hostDescs_ : descs_;
        d_.writeSet(dsT1_, {&bBuf, &dBuf, &planesA_, &tables_});
    }

    void begin() {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKCHECK(vkBeginCommandBuffer(cmd_, &bi));
    }
    void submitAndWait() {
        VKCHECK(vkEndCommandBuffer(cmd_));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_;
        VKCHECK(vkResetFences(d_.dev_, 1, &fence_));
        {
            std::lock_guard<std::mutex> l(queue_->m);
            VKCHECK(vkQueueSubmit(queue_->q, 1, &si, fence_));
        }
        VKCHECK(vkWaitForFences(d_.dev_, 1, &fence_, VK_TRUE, UINT64_MAX));
    }
    void waitIdle() {
        if (!queue_) return;
        std::lock_guard<std::mutex> l(queue_->m);
        vkQueueWaitIdle(queue_->q);
    }
    // One stage's writes are visible to the next.
    void barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                           VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0,
                             nullptr);
    }
    template <typename PC> void dispatch(DecodePipe p, VkDescriptorSet ds, const PC& pc, uint32_t x, uint32_t y = 1,
                                         uint32_t z = 1) {
        static_assert(sizeof(PC) <= kPushSize, "push constants too large");
        const VkPipelineLayout pl = d_.pipeLayouts_[d_.decodePipeBindings(p)];
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, d_.decodePipe(p));
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd_, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
        vkCmdDispatch(cmd_, x, y, z);
    }
    void stamp(uint32_t which) {
        if (queries_) vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queries_, which);
    }
    // Copies part of a device buffer to host memory (tests only: one submission each).
    void readBack(Buffer& b, VkDeviceSize offset, void* dst, size_t bytes) {
        Buffer tmp = d_.createBuffer(bytes, 0, kHostCoherent, 0, false, queue_->family);
        begin();
        VkBufferCopy c{offset, 0, (VkDeviceSize)bytes};
        vkCmdCopyBuffer(cmd_, b.buf, tmp.buf, 1, &c);
        submitAndWait();
        std::memcpy(dst, tmp.map, bytes);
        d_.destroy(tmp);
    }

    void release() {
        waitIdle();
        if (queries_) vkDestroyQueryPool(d_.dev_, queries_, nullptr);
        if (descPool_) vkDestroyDescriptorPool(d_.dev_, descPool_, nullptr);
        if (fence_) vkDestroyFence(d_.dev_, fence_, nullptr);
        if (pool_) vkDestroyCommandPool(d_.dev_, pool_, nullptr);
        queries_ = VK_NULL_HANDLE;
        descPool_ = VK_NULL_HANDLE;
        fence_ = VK_NULL_HANDLE;
        pool_ = VK_NULL_HANDLE;
        d_.destroyBuffers({&planesA_, &planesB_, &out_, &hostOut_, &tables_, &hostBytes_, &bytes_, &hostDescs_, &descs_});
        if (d_.flushFreeOnRelease_) waitIdle();
    }

    VulkanDevice& d_;
    const FrameLayout L_;
    const DecodeSettings s_;
    VulkanDevice::Queue* queue_ = nullptr;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkDescriptorPool descPool_ = VK_NULL_HANDLE;
    VkDescriptorSet dsT1_ = VK_NULL_HANDLE, dsAtoB_ = VK_NULL_HANDLE, dsBtoA_ = VK_NULL_HANDLE,
                    dsColor_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkQueryPool queries_ = VK_NULL_HANDLE;
    Buffer planesA_, planesB_, out_, hostOut_, tables_, hostBytes_, bytes_, hostDescs_, descs_;
    size_t capBytes_ = 0, capDescs_ = 0;
    uint32_t budget_ = 2000;
    std::vector<int> ws_, hs_, wanted_, order_;
    std::vector<BlockDesc> descsTmp_;
    int outW_ = 0, outH_ = 0;
};

}  // namespace

VkPipeline VulkanDevice::decodePipe(int which) {
    std::lock_guard<std::mutex> l(decodeMutex_);
    // None of the decoder's shaders uses subgroup operations. Each is made on first use.
    if (!decodePipes_[which]) {
        const uint32_t binds = decodePipeBindings(which);
        switch (which) {
        case D_T1: decodePipes_[which] = makePipe(dec_t1_spv, sizeof dec_t1_spv, binds, false); break;
        case D_ROWS: decodePipes_[which] = makePipe(dec_idwt_rows_spv, sizeof dec_idwt_rows_spv, binds, false); break;
        case D_COLS: decodePipes_[which] = makePipe(dec_idwt_cols_spv, sizeof dec_idwt_cols_spv, binds, false); break;
        default: decodePipes_[which] = makePipe(dec_color_spv, sizeof dec_color_spv, binds, false); break;
        }
    }
    return decodePipes_[which];
}

std::unique_ptr<DecoderSlot> VulkanDevice::createDecoderSlot(const FrameLayout& L, const DecodeSettings& s) {
    return std::make_unique<VulkanDecoderSlot>(*this, L, s);
}

}  // namespace gail
