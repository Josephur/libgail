// SPDX-License-Identifier: MIT
// Vulkan compute backend: color conversion, 9/7 DWT, quantization and EBCOT
// Tier-1 (context modeling + MQ coding) on any Vulkan 1.3 GPU.
//
// Each EncoderSlot owns a full set of device buffers and a command buffer that is
// recorded once and resubmitted for every frame, so several frames can be in
// flight per GPU (one per slot) while the CPU runs rate control / Tier-2.
#include "vulkan/vk_device.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "color_spv.h"
#include "color_yuv_spv.h"
#include "compact_spv.h"
#include "core/backend.h"
#include "core/t1_ref.h"
#include "kernels/color_params.h"
#include "dwt_2d_spv.h"
#include "dwt_cols_spv.h"
#include "dwt_rows_spv.h"
#include "quantize_spv.h"
#include "order_spv.h"
#include "scan_spv.h"
#include "t1_cm_spv.h"
#include "t1_mq_spv.h"

namespace gail {

namespace {


VkInstance g_instance = VK_NULL_HANDLE;
std::mutex g_instanceMutex;

// The shared instance, or VK_NULL_HANDLE when Vulkan is unusable here: no loader, or a
// loader without a driver (VK_ERROR_INCOMPATIBLE_DRIVER on a machine without a Vulkan
// GPU, e.g. a VM or server). Either way the Vulkan backend just has no devices.
VkInstance instance() {
    std::lock_guard<std::mutex> l(g_instanceMutex);
    static bool unusable = false;
    if (g_instance || unusable) return g_instance;
    unusable = true;  // until proven otherwise
    if (!vkLoadLoader()) return VK_NULL_HANDLE;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "gail";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    const char* layers[] = {"VK_LAYER_KHRONOS_validation"};
    if (const char* v = std::getenv("GAIL_VK_VALIDATION"); v && *v == '1') {
        ci.enabledLayerCount = 1;
        ci.ppEnabledLayerNames = layers;
    }
#ifdef VK_EXT_layer_settings
    // Every compute pipeline here binds at most 10 storage buffers (well below Metal's
    // 31 direct buffer slots). Telling MoltenVK to skip Metal argument buffers avoids
    // indirect argument-buffer dereferences and lets it keep all dispatches of a frame
    // in one Metal compute encoder. Other Vulkan drivers ignore settings for "MoltenVK",
    // and setting MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS in the environment overrides this.
    bool hasLayerSettings = false;
    if (vkEnumerateInstanceExtensionProperties && !std::getenv("MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS")) {
        uint32_t n = 0;
        if (vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr) == VK_SUCCESS && n > 0) {
            std::vector<VkExtensionProperties> exts(n);
            if (vkEnumerateInstanceExtensionProperties(nullptr, &n, exts.data()) == VK_SUCCESS) {
                hasLayerSettings = std::any_of(exts.begin(), exts.end(), [](const VkExtensionProperties& e) {
                    return std::strcmp(e.extensionName, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME) == 0;
                });
            }
        }
    }
    const char* instExts[] = {VK_EXT_LAYER_SETTINGS_EXTENSION_NAME};
    const VkBool32 kUseArgBufs = VK_FALSE;
    VkLayerSettingEXT mvkArgBufs{"MoltenVK", "MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS",
                                 VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &kUseArgBufs};
    VkLayerSettingsCreateInfoEXT layerSettings{VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT};
    layerSettings.settingCount = 1;
    layerSettings.pSettings = &mvkArgBufs;
    if (hasLayerSettings) {
        ci.pNext = &layerSettings;
        ci.enabledExtensionCount = 1;
        ci.ppEnabledExtensionNames = instExts;
    }
#endif
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ci, nullptr, &inst) != VK_SUCCESS) {
#ifdef VK_EXT_layer_settings
        if (hasLayerSettings) {
            ci.pNext = nullptr;
            ci.enabledExtensionCount = 0;
            ci.ppEnabledExtensionNames = nullptr;
            if (vkCreateInstance(&ci, nullptr, &inst) != VK_SUCCESS) return VK_NULL_HANDLE;
        } else
#endif
            return VK_NULL_HANDLE;
    }
    if (!vkLoadInstance(inst)) return VK_NULL_HANDLE;  // a loader older than Vulkan 1.3
    g_instance = inst;
    unusable = false;
    return g_instance;
}

// Push-constant blocks (must match the GLSL declarations).
struct PcColor {
    uint32_t numPixels, writeXyz;
};
struct PcColorYuv {
    uint32_t numPixels, width, active, offset, fmt, writeXyz;
    float crR, cbG, crG, cbB;
};
struct PcDwt {
    uint32_t stride, planeSize, w, h;
};
struct PcQuant {
    uint32_t numCblks, stride, planeSize;
};
struct PcT1cm {
    uint32_t numCblks, symCapacity, maxPasses, stride, planeSize;
};
struct PcT1mq {
    uint32_t numCblks, outCapacity, soloCount, quadCount;
};
struct PcOrder {
    uint32_t numCblks;
};
struct PcScan {
    uint32_t numCblks;
};
struct PcCompact {
    uint32_t numCblks, dataCapacity, passCapacity;
};

enum Pipe { P_COLOR, P_COLOR_YUV, P_DWT2D, P_ROWS, P_COLS, P_QUANT, P_T1CM, P_T1MQ, P_SCAN, P_COMPACT, P_ORDER, P_COUNT };

static_assert(P_COUNT <= VulkanDevice::kMaxPipes, "more encoder pipelines than the device has room for");

enum Stamp { TS_START, TS_UPLOAD, TS_COLOR, TS_DWT, TS_QUANT, TS_T1CM, TS_T1MQ, TS_END, TS_COUNT };

// Buffer capacities of one slot, and the device-local memory they add up to. Kept in one
// place so the pipeline can size the number of frames in flight before anything is
// allocated.
struct SlotSizes {
    size_t npix = 0, n = 0, bands = 0, inBytes = 0, symCap = 0, outCap = 0, passCap = 0, dataCap = 0, lut3d = 0;
    // allocation granularity assumed for the estimate
    static size_t page(size_t b) { return (b + (2u << 20) - 1) & ~(size_t)((2u << 20) - 1); }
    size_t deviceBytes(bool includeHostCoherent, bool includeHostCached, bool umaInput) const {
        const size_t sizes[] = {umaInput ? (size_t)0 : ((inBytes + 3) & ~(size_t)3),
                                65536 * 4,   CP_COUNT * 4, lut3d,       npix * 12,
                                npix * 12,   n * kCblkArea * 4, n * 16,       bands * 16,  n * 16,      passCap * 4,
                                passCap * 4, passCap * 4,       n * 2 * 24 * 4, symCap,    outCap,      64,
                                (n + 1) * 8, n * 4,             npix * 6 + 64};
        size_t total = 0;
        for (size_t b : sizes)
            if (b) total += page(b);
        if (includeHostCoherent) {
            for (size_t b : {inBytes, (size_t)64}) total += page(b);
        }
        if (includeHostCached) {
            for (size_t b : {n * 20, passCap * 8, dataCap, (size_t)128}) total += page(b);
        }
        return total;
    }
};

SlotSizes slotSizes(const FrameLayout& L, const EncodeSettings& s, uint32_t maxStorageRange) {
    SlotSizes z;
    z.npix = (size_t)L.width * L.height;
    z.n = (size_t)L.numCblks();
    z.bands = L.bands.size();
    z.inBytes = s.input.bytes();
    // Generous capacities, bounded by the device's maxStorageBufferRange (minimum 128 MiB
    // in Vulkan, which holds >134M symbols - >3x typical 4K frames); overflow is detected
    // on the GPU and falls back to the CPU coder with exact output.
    const size_t maxBuf = (size_t)maxStorageRange & ~(size_t)15;
    z.symCap = std::min<size_t>(std::max<size_t>(64ull << 20, z.n * 6144), maxBuf);
    z.outCap = std::min<size_t>((z.symCap / 2 + z.n * 80 + 15) & ~(size_t)15, maxBuf);
    z.passCap = z.n * kMaxPasses;
    z.dataCap = std::min<size_t>(std::max<size_t>(32ull << 20, z.n * 2048), maxBuf);
    ColorConverter probe(s.color);  // sizes the optional 3D LUT buffer
    z.lut3d = std::max<size_t>(16, probe.lut3d().size() * 4);
    return z;
}

class VulkanSlot : public EncoderSlot {
public:
    VulkanSlot(VulkanDevice& d, const FrameLayout& L, const EncodeSettings& s) : d_(d), L_(L), s_(s) {
        try {
            init(d, L, s);
        } catch (...) {
            release();
            throw;
        }
    }
    ~VulkanSlot() override { release(); }

private:
    void init(VulkanDevice& d, const FrameLayout& L, const EncodeSettings& s) {
        const uint32_t qi = d.nextQueue_.fetch_add(1);
        queue_ = &d.queues_[qi % d.queues_.size()];
        xferQueue_ = d.xferQueues_.empty() ? queue_ : &d.xferQueues_[qi % d.xferQueues_.size()];
        const uint32_t qFam = queue_->family;
        const uint32_t xFam = xferQueue_->family;
        const SlotSizes z = slotSizes(L, s, d.maxStorageBufferRange_);
        const size_t npix = z.npix;
        n_ = (uint32_t)z.n;
        symCap_ = z.symCap;
        outCap_ = z.outCap;
        passCap_ = z.passCap;
        dataCap_ = z.dataCap;
        inBytes_ = z.inBytes;
        const size_t inAlloc = (inBytes_ + 3) & ~3ull;
        if (d.umaInput_) {
            // Unified memory (e.g. Apple Silicon): the GPU reads the host-written input
            // buffer directly with no staging copy or transfer semaphore.
            staging_ = d.createBuffer(inAlloc, 0, kDevLocal | kHostCached, kDevLocal | kHostCoherent, true, qFam, qFam);
        } else {
            staging_ = d.createBuffer(inBytes_, 0, kHostCoherent, 0, false, qFam, xFam);
            rgb_ = d.createBuffer(inAlloc, 0, kDevLocal, 0, true, qFam, xFam);
        }
        lut_ = d.createBuffer(65536 * 4, 0, kDevLocal, 0, true, qFam);
        params_ = d.createBuffer(CP_COUNT * 4, 0, kDevLocal, 0, true, qFam);
        lut3d_ = d.createBuffer(z.lut3d, 0, kDevLocal, 0, true, qFam);
        frameParams_ = d.createBuffer(64, 0, kHostCoherent, 0, true, qFam);
        planesA_ = d.createBuffer(npix * 3 * 4, 0, kDevLocal, 0, true, qFam);
        planesB_ = d.createBuffer(npix * 3 * 4, 0, kDevLocal, 0, true, qFam);
        coeffs_ = d.createBuffer((size_t)n_ * kCblkArea * 4, 0, kDevLocal, 0, true, qFam);
        cblkTab_ = d.createBuffer((size_t)n_ * 16, 0, kDevLocal, 0, true, qFam);
        bandTab_ = d.createBuffer(L.bands.size() * 16, 0, kDevLocal, 0, true, qFam);
        info_ = d.createBuffer((size_t)n_ * 16, 0, kDevLocal, 0, true, qFam);
        passEnd_ = d.createBuffer(passCap_ * 4, 0, kDevLocal, 0, true, qFam);
        passDist_ = d.createBuffer(passCap_ * 4, 0, kDevLocal, 0, true, qFam);
        passLen_ = d.createBuffer(passCap_ * 4, 0, kDevLocal, 0, true, qFam);
        chunks_ = d.createBuffer((size_t)n_ * 2 * 24 * 4, 0, kDevLocal, 0, true, qFam);
        symbols_ = d.createBuffer(symCap_, 0, kDevLocal, 0, true, qFam);
        out_ = d.createBuffer(outCap_, 0, kDevLocal, 0, true, qFam);
        counters_ = d.createBuffer(64, 0, kDevLocal, 0, true, qFam);
        offsets_ = d.createBuffer(((size_t)n_ + 1) * 8, 0, kDevLocal, 0, true, qFam);
        perm_ = d.createBuffer((size_t)n_ * 4, 0, kDevLocal, 0, true, qFam);
        xyz_ = d.createBuffer(npix * 6 + 64, 0, kDevLocal, 0, true, qFam);
        hostInfo_ = d.createBuffer((size_t)n_ * 20, 0, kHostCached, kHostCoherent, true, qFam);
        hostPass_ = d.createBuffer(passCap_ * 8, 0, kHostCached, kHostCoherent, true, qFam);
        hostData_ = d.createBuffer(dataCap_, 0, kHostCached, kHostCoherent, true, qFam);
        hostSmall_ = d.createBuffer(128, 0, kHostCached, kHostCoherent, false, qFam);
        setSlopeThreshold(0.0);

        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.queueFamilyIndex = qFam;
        VKCHECK(vkCreateCommandPool(d.dev_, &pci, nullptr, &pool_));
        if (!d.umaInput_) {
            pci.queueFamilyIndex = xFam;
            VKCHECK(vkCreateCommandPool(d.dev_, &pci, nullptr, &xferPool_));
        }
        uploadStatic();

        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool_;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 2;
        VkCommandBuffer cbs[2];
        VKCHECK(vkAllocateCommandBuffers(d.dev_, &cai, cbs));
        cmd_ = cbs[0];
        cmdDebug_ = cbs[1];
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VKCHECK(vkCreateFence(d.dev_, &fci, nullptr, &fence_));
        if (!d.umaInput_) {
            cai.commandPool = xferPool_;
            cai.commandBufferCount = 1;
            VKCHECK(vkAllocateCommandBuffers(d.dev_, &cai, &cmdUpload_));
            VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            VKCHECK(vkCreateSemaphore(d.dev_, &sci, nullptr, &uploaded_));
            recordUpload(cmdUpload_);
        }
        if (d.timestamps_) {
            VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = TS_COUNT;
            VKCHECK(vkCreateQueryPool(d.dev_, &qpci, nullptr, &queries_));
        }

        // One private descriptor pool per slot so drivers that back pools with a shared
        // argument buffer (MoltenVK) never alias resources across slots in flight.
        descPool_ = d.createDescriptorPool(9, 45);
        const bool fuseL0 = L.levels > 0 && L.width >= 2 && L.height >= 2;
        const Buffer& inBuf = d.umaInput_ ? staging_ : rgb_;
        const Buffer& colorOutBuf = fuseL0 ? planesB_ : planesA_;
        dsColor_ = d.makeSet(descPool_, {&inBuf, &lut_, &params_, &colorOutBuf, &xyz_, &lut3d_});
        dsAtoB_ = d.makeSet(descPool_, {&planesA_, &planesB_});
        dsBtoA_ = d.makeSet(descPool_, {&planesB_, &planesA_});
        dsQuant_ = d.makeSet(descPool_, {&planesA_, &cblkTab_, &bandTab_, &coeffs_});
        dsT1cm_ = d.makeSet(descPool_,
                            {&planesA_, &cblkTab_, &info_, &passEnd_, &passDist_, &chunks_, &symbols_, &counters_,
                             &bandTab_, &frameParams_});
        dsOrder_ = d.makeSet(descPool_, {&info_, &passEnd_, &perm_});
        dsT1mq_ = d.makeSet(descPool_, {&info_, &passEnd_, &passLen_, &chunks_, &symbols_, &out_, &counters_, &perm_});
        dsScan_ = d.makeSet(descPool_, {&info_, &offsets_});
        dsCompact_ =
            d.makeSet(descPool_, {&info_, &offsets_, &out_, &passLen_, &passDist_, &hostInfo_, &hostPass_, &hostData_});

        record(cmd_, false);
        record(cmdDebug_, true);
    }

    // Frees whatever init() got to (also after a failed construction). Only this slot's
    // queues are drained, so other slots of the device keep running: a slot can be given
    // up mid-stream when device memory gets scarce.
    void release() {
        if (queue_) {
            std::lock_guard<std::mutex> l(queue_->m);
            vkQueueWaitIdle(queue_->q);
        }
        if (xferQueue_ && xferQueue_ != queue_) {
            std::lock_guard<std::mutex> l(xferQueue_->m);
            vkQueueWaitIdle(xferQueue_->q);
        }
        if (queries_) vkDestroyQueryPool(d_.dev_, queries_, nullptr);
        for (VkEvent e : events_) vkDestroyEvent(d_.dev_, e, nullptr);
        events_.clear();
        if (descPool_) vkDestroyDescriptorPool(d_.dev_, descPool_, nullptr);
        if (uploaded_) vkDestroySemaphore(d_.dev_, uploaded_, nullptr);
        if (fence_) vkDestroyFence(d_.dev_, fence_, nullptr);
        if (pool_) vkDestroyCommandPool(d_.dev_, pool_, nullptr);
        if (xferPool_) vkDestroyCommandPool(d_.dev_, xferPool_, nullptr);
        queries_ = VK_NULL_HANDLE;
        descPool_ = VK_NULL_HANDLE;
        uploaded_ = VK_NULL_HANDLE;
        fence_ = VK_NULL_HANDLE;
        pool_ = xferPool_ = VK_NULL_HANDLE;
        d_.destroyBuffers({&staging_, &rgb_, &lut_, &params_, &lut3d_, &frameParams_, &planesA_, &planesB_, &coeffs_,
                           &cblkTab_, &bandTab_, &info_, &passEnd_, &passDist_, &passLen_, &chunks_, &symbols_, &out_,
                           &counters_, &offsets_, &perm_, &xyz_, &hostInfo_, &hostPass_, &hostData_, &hostSmall_});
        if (d_.flushFreeOnRelease_ && queue_) {
            std::lock_guard<std::mutex> l(queue_->m);
            vkQueueWaitIdle(queue_->q);
        }
    }

public:
    void* inputBuffer() override { return staging_.map; }

    void setSlopeThreshold(double t) override {
        float* fp = (float*)frameParams_.map;
        fp[0] = (float)t;
        fp[1] = (float)s_.bitsPerSymbol;
    }

    void encode(const void* frame, Tier1Frame& out, FrameTimings* tm, FrameDebug* dbg) override {
        const auto t0 = std::chrono::steady_clock::now();
        const size_t npix = (size_t)L_.width * L_.height;
        if (frame != staging_.map) std::memcpy(staging_.map, frame, inBytes_);
        submitAndWait(dbg ? cmdDebug_ : cmd_);

        const uint32_t* small = (const uint32_t*)hostSmall_.map;
        const uint32_t flags = small[2];
        const uint32_t totalData = small[16];  // scan totals copied after the counters
        const uint32_t totalPasses = small[17];
        if (dbg) {
            dbg->xyz12.resize(npix * 3);
            readBack(xyz_, dbg->xyz12.data(), npix * 6);
            if (dbg->full) {
                dbg->coeffs.resize((size_t)n_ * kCblkArea);
                readBack(coeffs_, dbg->coeffs.data(), (size_t)n_ * kCblkArea * 4);
                dbg->wavelet.resize(npix * 3);
                readBack(planesA_, dbg->wavelet.data(), npix * 12);
            }
        }
        if (flags || totalData > dataCap_ || totalPasses > passCap_) {
            // Capacity overflow (pathological content): redo Tier-1 on the CPU from the
            // GPU-quantized coefficients so the output stays exact.
            if (d_.log())
                d_.log()(LogLevel::Warning, "vulkan: Tier-1 buffer overflow (flags " + std::to_string(flags) +
                                               "), using CPU fallback for this frame");
            cpuFallback(out);
        } else {
            out.info.resize(n_);
            std::memcpy(out.info.data(), hostInfo_.map, (size_t)n_ * sizeof(CblkInfo));
            const uint32_t* hp = (const uint32_t*)hostPass_.map;
            out.passLen.assign(hp, hp + totalPasses);
            out.passDist.assign((const int32_t*)hp + passCap_, (const int32_t*)hp + passCap_ + totalPasses);
            out.data.assign((const uint8_t*)hostData_.map, (const uint8_t*)hostData_.map + totalData);
        }
        if (tm) {
            tm->symbols = small[0];
            tm->codedBytes = totalData;
            tm->total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            fillTimings(*tm);
        }
    }

private:
    void submitAndWait(VkCommandBuffer cb) {
        if (d_.umaInput_) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cb;
            {
                std::lock_guard<std::mutex> l(queue_->m);
                VKCHECK(vkQueueSubmit(queue_->q, 1, &si, fence_));
            }
            VKCHECK(vkWaitForFences(d_.dev_, 1, &fence_, VK_TRUE, UINT64_MAX));
            VKCHECK(vkResetFences(d_.dev_, 1, &fence_));
            return;
        }
        VkSubmitInfo up{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        up.commandBufferCount = 1;
        up.pCommandBuffers = &cmdUpload_;
        up.signalSemaphoreCount = 1;
        up.pSignalSemaphores = &uploaded_;
        {
            std::lock_guard<std::mutex> l(xferQueue_->m);
            VKCHECK(vkQueueSubmit(xferQueue_->q, 1, &up, VK_NULL_HANDLE));
        }
        const VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &uploaded_;
        si.pWaitDstStageMask = &waitStage;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        {
            std::lock_guard<std::mutex> l(queue_->m);
            VKCHECK(vkQueueSubmit(queue_->q, 1, &si, fence_));
        }
        VKCHECK(vkWaitForFences(d_.dev_, 1, &fence_, VK_TRUE, UINT64_MAX));
        VKCHECK(vkResetFences(d_.dev_, 1, &fence_));
    }

    // One-off transfer through a temporary host-visible buffer.
    void transfer(Buffer& devBuf, const void* src, void* dst, size_t bytes) {
        Buffer tmp = d_.createBuffer(bytes, 0, kHostCached, kHostCoherent, false, queue_->family);
        if (src) std::memcpy(tmp.map, src, bytes);
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool_;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VkCommandBuffer cb;
        VKCHECK(vkAllocateCommandBuffers(d_.dev_, &cai, &cb));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);
        VkBufferCopy c{0, 0, bytes};
        if (src) vkCmdCopyBuffer(cb, tmp.buf, devBuf.buf, 1, &c);
        else vkCmdCopyBuffer(cb, devBuf.buf, tmp.buf, 1, &c);
        vkEndCommandBuffer(cb);
        VkFence f;
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        vkCreateFence(d_.dev_, &fci, nullptr, &f);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        {
            std::lock_guard<std::mutex> l(queue_->m);
            VKCHECK(vkQueueSubmit(queue_->q, 1, &si, f));
        }
        vkWaitForFences(d_.dev_, 1, &f, VK_TRUE, UINT64_MAX);
        vkDestroyFence(d_.dev_, f, nullptr);
        vkFreeCommandBuffers(d_.dev_, cai.commandPool, 1, &cb);
        if (dst) std::memcpy(dst, tmp.map, bytes);
        d_.destroy(tmp);
    }
    void readBack(Buffer& b, void* dst, size_t bytes) { transfer(b, nullptr, dst, bytes); }

    void uploadStatic() {
        ColorConverter cc(s_.color);
        transfer(lut_, cc.lut().data(), nullptr, 65536 * 4);
        transfer(params_, cc.params().data(), nullptr, CP_COUNT * 4);
        if (!cc.lut3d().empty()) transfer(lut3d_, cc.lut3d().data(), nullptr, cc.lut3d().size() * 4);
        std::vector<uint32_t> tab((size_t)n_ * 4);
        for (uint32_t i = 0; i < n_; ++i) {
            const CodeBlock& cb = L_.cblks[i];
            const Subband& b = L_.bands[cb.band];
            tab[4 * i] = (uint32_t)cb.band;
            tab[4 * i + 1] = (uint32_t)(b.px0 + cb.x0);
            tab[4 * i + 2] = (uint32_t)(b.py0 + cb.y0);
            tab[4 * i + 3] = (uint32_t)cb.w | ((uint32_t)cb.h << 8) | ((uint32_t)b.orient << 16) | ((uint32_t)b.comp << 20);
        }
        transfer(cblkTab_, tab.data(), nullptr, tab.size() * 4);
        std::vector<uint32_t> bt(L_.bands.size() * 4, 0);
        for (size_t i = 0; i < L_.bands.size(); ++i) {
            const Subband& b = L_.bands[i];
            const float inv = 1.0f / b.delta;
            const float scale = (float)((double)b.delta * b.delta * b.weight);
            std::memcpy(&bt[4 * i], &inv, 4);
            bt[4 * i + 1] = ((1u << b.Mb) << kFracBits) - 1;
            std::memcpy(&bt[4 * i + 2], &scale, 4);
        }
        transfer(bandTab_, bt.data(), nullptr, bt.size() * 4);
    }

    // Stage-to-stage dependency inside one frame. With events (default), the wait only
    // covers this frame's previous stage, so stages of other frames submitted to the same
    // queue may overlap; a pipeline barrier would also wait for every earlier submission.
    void stageSync(VkCommandBuffer cb) {
        if (!useEvents_) {
            barrier(cb);
            return;
        }
        if (evIdx_ >= events_.size()) {
            VkEvent e;
            VkEventCreateInfo eci{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
            eci.flags = VK_EVENT_CREATE_DEVICE_ONLY_BIT;
            VKCHECK(vkCreateEvent(d_.dev_, &eci, nullptr, &e));
            events_.push_back(e);
        }
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                           VK_ACCESS_2_TRANSFER_WRITE_BIT;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        VkEvent e = events_[evIdx_++];
        vkCmdSetEvent2(cb, e, &di);
        vkCmdWaitEvents2(cb, 1, &e, &di);
    }

    void barrier(VkCommandBuffer cb) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                           VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr,
                             0, nullptr);
    }
    template <typename PC> void dispatch(VkCommandBuffer cb, Pipe p, VkDescriptorSet ds, const PC& pc, uint32_t x,
                                         uint32_t y = 1, uint32_t z = 1) {
        static_assert(sizeof(PC) <= kPushSize, "push constants too large");
        const VkPipelineLayout pl = d_.pipeLayouts_[d_.pipeBindings_[p]];
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, d_.pipes_[p]);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
        vkCmdDispatch(cb, x, y, z);
    }
    void stamp(VkCommandBuffer cb, Stamp s) {
        if (queries_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queries_, s);
    }

    void recordUpload(VkCommandBuffer cb) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VKCHECK(vkBeginCommandBuffer(cb, &bi));
        VkBufferCopy c{0, 0, (VkDeviceSize)inBytes_};
        vkCmdCopyBuffer(cb, staging_.buf, rgb_.buf, 1, &c);
        VKCHECK(vkEndCommandBuffer(cb));
    }

    void record(VkCommandBuffer cb, bool debug) {
        const uint32_t W = L_.width, H = L_.height, npix = W * H;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VKCHECK(vkBeginCommandBuffer(cb, &bi));
        if (queries_) vkCmdResetQueryPool(cb, queries_, 0, TS_COUNT);
        // Events are reset at the end of the previous use of this command buffer (below).
        evIdx_ = evBase_;
        stamp(cb, TS_START);
        vkCmdFillBuffer(cb, counters_.buf, 0, 64, 0);
        stageSync(cb);
        stamp(cb, TS_UPLOAD);

        const FrameFormat& in = s_.input;
        // Level 0 uses the fused 2D DWT (planesB -> planesA) when the frame is at least 2x2,
        // so color writes to planesB in that case and level 0 lands all four subbands directly
        // in planesA without an intermediate full-frame round-trip.
        const bool fuseL0 = L_.levels > 0 && W >= 2 && H >= 2;
        if (in.kind == FrameFormat::Kind::Planar) {
            PcColorYuv py{npix, W,
                          (uint32_t)in.activeW | ((uint32_t)in.activeH << 16), (uint32_t)in.ox | ((uint32_t)in.oy << 16),
                          (uint32_t)in.bits | (in.fullRange ? 256u : 0u) | ((uint32_t)in.chroma << 9) |
                              ((uint32_t)in.sx << 11) | ((uint32_t)in.sy << 12) | (in.rgb ? 1u << 13 : 0u),
                          debug ? 1u : 0u};
            in.matrix(py.crR, py.cbG, py.crG, py.cbB);
            dispatch(cb, P_COLOR_YUV, dsColor_, py, (npix + 255) / 256);
        } else {
            PcColor pc{npix, debug ? 1u : 0u};
            dispatch(cb, P_COLOR, dsColor_, pc, (npix + 255) / 256);
        }
        stageSync(cb);
        stamp(cb, TS_COLOR);

        uint32_t w = W, h = H;
        for (int l = 0; l < L_.levels; ++l) {
            if (l == 0 && fuseL0) {
                PcDwt d2{W, npix, w, h};
                dispatch(cb, P_DWT2D, dsBtoA_, d2, (w + 63) / 64, (h + 63) / 64, 3);
                stageSync(cb);
            } else {
                PcDwt r{W, npix, w, h};
                dispatch(cb, P_ROWS, dsAtoB_, r, h, 3);
                stageSync(cb);
                PcDwt k{W, npix, w, h};
                dispatch(cb, P_COLS, dsBtoA_, k, (w + 31) / 32, (h + 63) / 64, 3);
                stageSync(cb);
            }
            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }
        stamp(cb, TS_DWT);

        // Tier-1 quantizes each block itself; the coefficient buffer is only filled for the
        // debug taps (and by the CPU fallback).
        if (debug) {
            dispatch(cb, P_QUANT, dsQuant_, quantPc(), n_ * kCblkArea / 256);
            stageSync(cb);
        }
        stamp(cb, TS_QUANT);

        PcT1cm cm{n_, (uint32_t)symCap_, (uint32_t)kMaxPasses, W, npix};
        dispatch(cb, P_T1CM, dsT1cm_, cm, n_);
        stageSync(cb);
        stamp(cb, TS_T1CM);

        PcOrder po{n_};
        dispatch(cb, P_ORDER, dsOrder_, po, 1);
        stageSync(cb);
        const uint32_t soloCount = std::min<uint32_t>(n_, 4u);
        const uint32_t quadCount = std::min<uint32_t>(n_ - soloCount, 32u);
        const uint32_t restCount = n_ - soloCount - quadCount;
        const uint32_t mqWgs = soloCount + (quadCount + 3u) / 4u + (restCount + 31u) / 32u;
        PcT1mq mq{n_, (uint32_t)outCap_, soloCount, quadCount};
        dispatch(cb, P_T1MQ, dsT1mq_, mq, mqWgs);
        stageSync(cb);
        stamp(cb, TS_T1MQ);

        PcScan sc{n_};
        dispatch(cb, P_SCAN, dsScan_, sc, 1);
        stageSync(cb);
        PcCompact cp{n_, (uint32_t)dataCap_, (uint32_t)passCap_};
        dispatch(cb, P_COMPACT, dsCompact_, cp, n_);
        stageSync(cb);
        VkBufferCopy c1{0, 0, 64};
        vkCmdCopyBuffer(cb, counters_.buf, hostSmall_.buf, 1, &c1);
        VkBufferCopy c2{(VkDeviceSize)n_ * 8, 64, 8};  // totals: data bytes, passes
        vkCmdCopyBuffer(cb, offsets_.buf, hostSmall_.buf, 1, &c2);
        VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
        stamp(cb, TS_END);
        for (size_t i = evBase_; i < evIdx_; ++i) vkCmdResetEvent2(cb, events_[i], VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        evBase_ = evIdx_;  // the debug command buffer gets its own events
        VKCHECK(vkEndCommandBuffer(cb));
    }

    void fillTimings(FrameTimings& tm) {
        tm.upload = tm.color = tm.dwt = tm.quant = tm.t1 = tm.t1cm = tm.t1mq = tm.download = tm.gpu = 0.0;
        if (!queries_) return;
        uint64_t ts[TS_COUNT];
        if (vkGetQueryPoolResults(d_.dev_, queries_, 0, TS_COUNT, sizeof ts, ts, 8,
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS)
            return;
        double d[TS_COUNT - 1];
        if (!d_.readTimestamps(ts, TS_COUNT, tm.total, d)) return;
        tm.upload = 0;  // runs on the copy engine, overlapped with other frames
        tm.color = d[TS_COLOR - 1];
        tm.dwt = d[TS_DWT - 1];
        tm.quant = d[TS_QUANT - 1];
        tm.t1cm = d[TS_T1CM - 1];
        tm.t1mq = d[TS_T1MQ - 1];
        tm.t1 = tm.t1cm + tm.t1mq;
        tm.download = d[TS_END - 1];
        tm.gpu = 0.0;
        for (double v : d) tm.gpu += v;
    }

    PcQuant quantPc() const { return PcQuant{n_, (uint32_t)L_.width, (uint32_t)(L_.width * L_.height)}; }
    // Fills the coefficient buffer from the wavelet planes of the last frame (one-off).
    void runQuant() {
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool_;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VkCommandBuffer cb;
        VKCHECK(vkAllocateCommandBuffers(d_.dev_, &cai, &cb));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKCHECK(vkBeginCommandBuffer(cb, &bi));
        dispatch(cb, P_QUANT, dsQuant_, quantPc(), n_ * kCblkArea / 256);
        barrier(cb);
        VKCHECK(vkEndCommandBuffer(cb));
        VkFence f;
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VKCHECK(vkCreateFence(d_.dev_, &fci, nullptr, &f));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        {
            std::lock_guard<std::mutex> l(queue_->m);
            VKCHECK(vkQueueSubmit(queue_->q, 1, &si, f));
        }
        vkWaitForFences(d_.dev_, 1, &f, VK_TRUE, UINT64_MAX);
        vkDestroyFence(d_.dev_, f, nullptr);
        vkFreeCommandBuffers(d_.dev_, pool_, 1, &cb);
    }
    void cpuFallback(Tier1Frame& out) {
        std::vector<uint32_t> coeffs((size_t)n_ * kCblkArea);
        runQuant();
        readBack(coeffs_, coeffs.data(), coeffs.size() * 4);
        out.info.assign(n_, CblkInfo{});
        out.data.clear();
        out.passLen.clear();
        out.passDist.clear();
        T1Result r;
        for (uint32_t i = 0; i < n_; ++i) {
            const CodeBlock& cb = L_.cblks[i];
            t1EncodeRef(coeffs.data() + (size_t)i * kCblkArea, cb.w, cb.h, L_.bands[cb.band].orient, r);
            CblkInfo& ci = out.info[i];
            ci.nbps = r.nbps;
            ci.numPasses = r.numPasses;
            ci.dataOffset = (uint32_t)out.data.size();
            ci.dataLen = (uint32_t)r.data.size();
            ci.passBase = (uint32_t)out.passLen.size();
            out.data.insert(out.data.end(), r.data.begin(), r.data.end());
            out.passLen.insert(out.passLen.end(), r.passLen, r.passLen + r.numPasses);
            out.passDist.insert(out.passDist.end(), r.passDist, r.passDist + r.numPasses);
        }
    }

    VulkanDevice& d_;
    const FrameLayout& L_;
    EncodeSettings s_;
    uint32_t n_ = 0;
    size_t symCap_ = 0, outCap_ = 0, passCap_ = 0, dataCap_ = 0, inBytes_ = 0;
    Buffer staging_, rgb_, lut_, params_, lut3d_, frameParams_, planesA_, planesB_, coeffs_, cblkTab_, bandTab_, info_,
        passEnd_, passDist_, passLen_, chunks_, symbols_, out_, counters_, offsets_, perm_, xyz_, hostInfo_, hostPass_,
        hostData_, hostSmall_;
    VkCommandPool pool_ = VK_NULL_HANDLE, xferPool_ = VK_NULL_HANDLE;
    VkDescriptorPool descPool_ = VK_NULL_HANDLE;
    VkDescriptorSet dsColor_ = VK_NULL_HANDLE, dsAtoB_ = VK_NULL_HANDLE, dsBtoA_ = VK_NULL_HANDLE,
                    dsQuant_ = VK_NULL_HANDLE, dsT1cm_ = VK_NULL_HANDLE, dsOrder_ = VK_NULL_HANDLE,
                    dsT1mq_ = VK_NULL_HANDLE, dsScan_ = VK_NULL_HANDLE, dsCompact_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE, cmdDebug_ = VK_NULL_HANDLE, cmdUpload_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkSemaphore uploaded_ = VK_NULL_HANDLE;
    VkQueryPool queries_ = VK_NULL_HANDLE;
    VulkanDevice::Queue* queue_ = nullptr;
    VulkanDevice::Queue* xferQueue_ = nullptr;
    std::vector<VkEvent> events_;
    size_t evIdx_ = 0, evBase_ = 0;
    // Measured on NVIDIA: no gain over barriers (frames still serialize), so opt-in only.
    bool useEvents_ = std::getenv("GAIL_VK_EVENTS") != nullptr;
};

}  // namespace

VulkanDevice::VulkanDevice(VkPhysicalDevice phys, const Logger& log) : phys_(phys), log_(log) {
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);
    name_ = props.deviceName;
    timestampPeriod_ = props.limits.timestampPeriod;
    maxStorageBufferRange_ = props.limits.maxStorageBufferRange;
    vkGetPhysicalDeviceMemoryProperties(phys, &memProps_);

    // Identify the largest device-local heap (same heap memory() inspects) and whether
    // host-visible buffers land on it (unified-memory GPUs such as Apple Silicon).
    uint64_t bestHeapSize = 0;
    for (uint32_t h = 0; h < memProps_.memoryHeapCount; ++h) {
        const VkMemoryHeap& mh = memProps_.memoryHeaps[h];
        if ((mh.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && mh.size > bestHeapSize) {
            bestHeapSize = mh.size;
            deviceHeap_ = h;
        }
    }
    auto onDeviceHeap = [&](VkMemoryPropertyFlags want, VkMemoryPropertyFlags fallback = 0) {
        uint32_t t = findType(~0u, want);
        if (t == UINT32_MAX && fallback) t = findType(~0u, fallback);
        return t != UINT32_MAX && memProps_.memoryTypes[t].heapIndex == deviceHeap_;
    };
    hostCoherentOnDeviceHeap_ = onDeviceHeap(kHostCoherent);
    hostCachedOnDeviceHeap_ = onDeviceHeap(kHostCached, kHostCoherent);

    VkPhysicalDeviceDriverProperties dp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceSubgroupProperties sgp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceSubgroupSizeControlProperties sscp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    dp.pNext = &sgp;
    sgp.pNext = &sscp;
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &dp;
    vkGetPhysicalDeviceProperties2(phys, &p2);
    driverId_ = (uint32_t)dp.driverID;
    flushFreeOnRelease_ = (driverId_ == kDriverIdMesaKosmicKrisp);
    const VkSubgroupFeatureFlags need = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
                                        VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
                                        VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
    if ((sgp.supportedOperations & need) != need || !(sgp.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT))
        throw std::runtime_error(name_ + ": missing subgroup operations");
    if (sgp.subgroupSize != 32) {
        if (sscp.minSubgroupSize <= 32 && sscp.maxSubgroupSize >= 32 &&
            (sscp.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT))
            forceSubgroup32_ = true;
        else
            throw std::runtime_error(name_ + ": Tier-1 kernel needs 32-wide subgroups");
    }

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
    family_ = UINT32_MAX;
    for (uint32_t i = 0; i < nq; ++i)  // prefer a dedicated compute queue
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            family_ = i;
            break;
        }
    if (family_ == UINT32_MAX)
        for (uint32_t i = 0; i < nq; ++i)
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                family_ = i;
                break;
            }
    if (family_ == UINT32_MAX) throw std::runtime_error("no compute queue");
    timestampValidBits_ = qf[family_].timestampValidBits;
    if (!timestampValidBits_ || !(timestampPeriod_ > 0.0f) || !std::isfinite(timestampPeriod_)) timestamps_ = false;
    // KosmicKrisp (Mesa Vulkan-on-Metal) returns flat values for queries 0..3 and 0 for
    // queries 4+ within a single command buffer despite advertising 64-bit timestamps.
    // Disable GPU timestamp queries there and report honest wall-clock timing instead.
    if (driverId_ == kDriverIdMesaKosmicKrisp) timestamps_ = false;
    // A transfer-only family maps to the copy (DMA) engines: uploads there overlap with
    // compute work of other frames in flight.
    xferFamily_ = family_;
    for (uint32_t i = 0; i < nq; ++i)
        if ((qf[i].queueFlags & VK_QUEUE_TRANSFER_BIT) &&
            !(qf[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT))) {
            xferFamily_ = i;
            break;
        }

    // Several queues: each frame slot submits to its own queue, so the stage barriers of
    // one frame do not serialize against other frames and their kernels overlap on the GPU
    // (hiding the serial MQ tail and small dispatches). Drivers such as MoltenVK expose
    // one queue per family across several identical compute-capable families (each backed
    // by its own Metal command queue); on MoltenVK a single Metal command queue still
    // overlaps adjacent command buffers without letting two 4K working sets thrash the
    // shared cache at once, so default to 1 queue there. GAIL_VK_QUEUES overrides.
    uint32_t wantQueues = driverId_ == VK_DRIVER_ID_MOLTENVK ? 1u : 8u;
    if (const char* q = std::getenv("GAIL_VK_QUEUES")) wantQueues = (uint32_t)std::max(1, std::atoi(q));
    wantQueues = std::min<uint32_t>(wantQueues, 8);
    struct FamReq {
        uint32_t fam;
        uint32_t count;
    };
    std::vector<FamReq> computeFams;
    uint32_t totalCompute = std::min<uint32_t>(qf[family_].queueCount, wantQueues);
    computeFams.push_back({family_, totalCompute});
    if (totalCompute < wantQueues) {
        for (uint32_t i = 0; i < nq && totalCompute < wantQueues; ++i) {
            if (i == family_ || (xferFamily_ != family_ && i == xferFamily_)) continue;
            if (!(qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) || qf[i].queueCount == 0) continue;
            if (timestamps_ && qf[i].timestampValidBits != timestampValidBits_) continue;
            const uint32_t take = std::min<uint32_t>(qf[i].queueCount, wantQueues - totalCompute);
            computeFams.push_back({i, take});
            totalCompute += take;
        }
    }
    numQueues_ = totalCompute;
    numComputeFamilies_ = (uint32_t)computeFams.size();
    numXfer_ = xferFamily_ == family_ ? numQueues_ : std::min<uint32_t>(qf[xferFamily_].queueCount, numQueues_);
    // Unified memory with no dedicated DMA engine (e.g. Apple Silicon): a buffer that is
    // both device-local and host-cached can be read straight by the color shader without
    // a RAM-to-RAM staging copy or transfer semaphore.
    umaInput_ = (xferFamily_ == family_) &&
                (findType(~0u, kDevLocal | kHostCached) != UINT32_MAX) &&
                !std::getenv("GAIL_VK_NO_UMA");

    std::vector<float> prio(8, 1.0f);
    std::vector<VkDeviceQueueCreateInfo> qcis;
    qcis.reserve(computeFams.size() + 1);
    for (const FamReq& fr : computeFams) {
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = fr.fam;
        qci.queueCount = fr.count;
        qci.pQueuePriorities = prio.data();
        qcis.push_back(qci);
    }
    if (xferFamily_ != family_) {
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = xferFamily_;
        qci.queueCount = numXfer_;
        qci.pQueuePriorities = prio.data();
        qcis.push_back(qci);
    }

    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.synchronization2 = VK_TRUE;
    f13.subgroupSizeControl = forceSubgroup32_;
    f13.computeFullSubgroups = forceSubgroup32_;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.pNext = &f13;
    f12.storageBuffer8BitAccess = VK_TRUE;
    f12.shaderInt8 = VK_TRUE;
    f12.timelineSemaphore = VK_TRUE;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.pNext = &f12;
    f11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f11;
    f2.features.shaderInt64 = VK_TRUE;
    f2.features.shaderInt16 = VK_TRUE;

    // VK_EXT_memory_budget tells how much device memory this process may still take
    // (other processes included); the pipeline sizes the frames in flight from it.
    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> exts(ne);
    vkEnumerateDeviceExtensionProperties(phys, nullptr, &ne, exts.data());
    const char* devExts[1] = {VK_EXT_MEMORY_BUDGET_EXTENSION_NAME};
    budgetExt_ = std::any_of(exts.begin(), exts.end(), [](const VkExtensionProperties& e) {
        return std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
    });

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = (uint32_t)qcis.size();
    dci.pQueueCreateInfos = qcis.data();
    dci.enabledExtensionCount = budgetExt_ ? 1 : 0;
    dci.ppEnabledExtensionNames = devExts;
    VKCHECK(vkCreateDevice(phys, &dci, nullptr, &dev_));
    for (const FamReq& fr : computeFams) {
        for (uint32_t i = 0; i < fr.count; ++i) {
            queues_.push_back({});
            queues_.back().family = fr.fam;
            vkGetDeviceQueue(dev_, fr.fam, i, &queues_.back().q);
        }
    }
    if (xferFamily_ != family_) {
        for (uint32_t i = 0; i < numXfer_; ++i) {
            xferQueues_.push_back({});
            xferQueues_.back().family = xferFamily_;
            vkGetDeviceQueue(dev_, xferFamily_, i, &xferQueues_.back().q);
        }
    }

    auto addPipe = [&](Pipe p, const uint32_t* code, size_t size, uint32_t binds, bool sg32) {
        pipeBindings_[p] = binds;
        pipes_[p] = makePipe(code, size, binds, sg32);
    };
    addPipe(P_COLOR, color_spv, sizeof color_spv, 6, false);
    addPipe(P_COLOR_YUV, color_yuv_spv, sizeof color_yuv_spv, 6, false);
    addPipe(P_DWT2D, dwt_2d_spv, sizeof dwt_2d_spv, 2, false);
    addPipe(P_ROWS, dwt_rows_spv, sizeof dwt_rows_spv, 2, false);
    addPipe(P_COLS, dwt_cols_spv, sizeof dwt_cols_spv, 2, false);
    addPipe(P_QUANT, quantize_spv, sizeof quantize_spv, 4, false);
    addPipe(P_T1CM, t1_cm_spv, sizeof t1_cm_spv, 10, true);
    addPipe(P_T1MQ, t1_mq_spv, sizeof t1_mq_spv, 8, false);
    addPipe(P_SCAN, scan_spv, sizeof scan_spv, 2, false);
    addPipe(P_COMPACT, compact_spv, sizeof compact_spv, 8, false);
    addPipe(P_ORDER, order_spv, sizeof order_spv, 3, false);
    if (log_) {
        char buf[512];
        const char* tsNote = timestamps_
                                 ? ""
                                 : (driverId_ == kDriverIdMesaKosmicKrisp
                                        ? ", GPU stage timestamps disabled on KosmicKrisp (wall-clock only)"
                                        : ", wall-clock timing only");
        std::snprintf(buf, sizeof buf, "vulkan: %s (%u compute queues%s, %u transfer queues%s, subgroup %u%s%s)",
                      name_.c_str(), numQueues_,
                      numComputeFamilies_ > 1 ? (" across " + std::to_string(numComputeFamilies_) + " families").c_str()
                                              : "",
                      numXfer_, umaInput_ ? ", zero-copy UMA" : "", sgp.subgroupSize,
                      forceSubgroup32_ ? " -> 32" : "", tsNote);
        log_(LogLevel::Info, buf);
    }
}

std::unique_ptr<EncoderSlot> VulkanDevice::createSlot(const FrameLayout& L, const EncodeSettings& s) {
    return std::make_unique<VulkanSlot>(*this, L, s);
}

uint64_t VulkanDevice::slotBytes(const FrameLayout& L, const EncodeSettings& s) const {
    return slotSizes(L, s, maxStorageBufferRange_)
        .deviceBytes(hostCoherentOnDeviceHeap_, hostCachedOnDeviceHeap_, umaInput_);
}

namespace {

// GPUs in the order both listVulkanDevices() and createVulkanDevices() number them.
std::vector<VkPhysicalDevice> vulkanGpus(VkInstance inst) {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> phys(n);
    vkEnumeratePhysicalDevices(inst, &n, phys.data());
    std::vector<VkPhysicalDevice> gpus;
    for (auto p : phys) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(p, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && !std::getenv("GAIL_VK_ALLOW_CPU")) continue;
        gpus.push_back(p);
    }
    return gpus;
}

}  // namespace

std::vector<DeviceInfo> listVulkanDevices() {
    VkInstance inst = instance();
    if (!inst) return {};
    std::vector<DeviceInfo> out;
    const auto gpus = vulkanGpus(inst);
    for (size_t i = 0; i < gpus.size(); ++i) {
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(gpus[i], nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> exts(ne);
        vkEnumerateDeviceExtensionProperties(gpus[i], nullptr, &ne, exts.data());
        const bool hasPci = std::any_of(exts.begin(), exts.end(), [](const VkExtensionProperties& e) {
            return std::strcmp(e.extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) == 0;
        });
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        if (hasPci) id.pNext = &pci;
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &id;
        vkGetPhysicalDeviceProperties2(gpus[i], &p2);
        DeviceInfo d;
        d.index = (int)i;
        d.name = p2.properties.deviceName;
        d.uuid = formatGpuUuid(id.deviceUUID);
        if (hasPci) {
            char s[32];
            std::snprintf(s, sizeof s, "%04x:%02x:%02x.%x", pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction);
            d.pciBusId = s;
        }
        VkPhysicalDeviceMemoryProperties mem;
        vkGetPhysicalDeviceMemoryProperties(gpus[i], &mem);
        for (uint32_t h = 0; h < mem.memoryHeapCount; ++h)
            if (mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) d.memoryBytes += mem.memoryHeaps[h].size;
        out.push_back(d);
    }
    return out;
}

std::vector<std::unique_ptr<Device>> createVulkanDevices(const std::vector<int>& select, const Logger& log) {
    VkInstance inst = instance();
    if (!inst) {
        if (log) log(LogLevel::Info, "vulkan: no Vulkan loader found");
        return {};
    }
    const auto gpus = vulkanGpus(inst);
    std::vector<std::unique_ptr<Device>> out;
    for (size_t i = 0; i < gpus.size(); ++i) {
        if (!select.empty() && std::find(select.begin(), select.end(), (int)i) == select.end()) continue;
        try {
            out.push_back(std::make_unique<VulkanDevice>(gpus[i], log));
        } catch (const std::exception& e) {
            if (log) log(LogLevel::Warning, "vulkan: skipping device " + std::to_string(i) + ": " + e.what());
        }
    }
    return out;
}

}  // namespace gail
