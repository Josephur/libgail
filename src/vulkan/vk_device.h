// SPDX-License-Identifier: MIT
// One Vulkan GPU as the encoder's and the decoder's slots see it: the logical device, its
// queues, buffers, per-binding-count descriptor/pipeline layouts, and compute pipelines
// from embedded SPIR-V.
//
// Each slot binds only its own buffers via its own descriptor pool (no global buffer device
// address tracking), so drivers such as MoltenVK keep slots resource-independent and can
// overlap multiple frames in flight across hardware compute queues.
#pragma once
#include "vulkan/vk_loader.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/backend.h"

namespace gail {

// VK_DRIVER_ID_MESA_KOSMICKRISP (added in Vulkan 1.4.326; numeric so Vulkan 1.3 headers
// still compile).
constexpr uint32_t kDriverIdMesaKosmicKrisp = 28;

// Converts consecutive query timestamps (count >= 2) into stage durations in milliseconds.
// Returns false and zeroes outMs if the readings are non-monotonic, flat when real work
// ran, or exceed the host wall-clock duration by an implausible margin.
inline bool decodeVulkanTimestamps(const uint64_t* ts, size_t count, uint32_t validBits, float timestampPeriod,
                                   double wallMs, double* outMs) {
    if (!outMs || count < 2) return false;
    const size_t stages = count - 1;
    for (size_t i = 0; i < stages; ++i) outMs[i] = 0.0;
    if (validBits == 0 || !(timestampPeriod > 0.0f) || !std::isfinite(timestampPeriod)) return false;
    const uint64_t mask = validBits >= 64 ? ~uint64_t(0) : ((uint64_t(1) << validBits) - 1);
    const double k = (double)timestampPeriod * 1e-6;
    // A synchronous submit-and-wait cannot have GPU stages longer than the host wall time
    // (leave generous margin for clock-rate skew and timer granularity).
    const double maxPlausible = std::max(wallMs * 2.0, 10.0) + 50.0;
    double total = 0.0;
    for (size_t i = 0; i < stages; ++i) {
        const uint64_t a = ts[i] & mask, b = ts[i + 1] & mask;
        if (validBits >= 64 && b < a) {
            for (size_t j = 0; j < stages; ++j) outMs[j] = 0.0;
            return false;
        }
        const uint64_t diff = (b - a) & mask;
        const double ms = (double)diff * k;
        if (!std::isfinite(ms) || ms < 0.0 || ms > maxPlausible) {
            for (size_t j = 0; j < stages; ++j) outMs[j] = 0.0;
            return false;
        }
        outMs[i] = ms;
        total += ms;
    }
    if (total > maxPlausible || (wallMs >= 1.0 && total == 0.0)) {
        for (size_t j = 0; j < stages; ++j) outMs[j] = 0.0;
        return false;
    }
    return true;
}

#define VKCHECK(x)                                                                                   \
    do {                                                                                             \
        VkResult r_ = (x);                                                                           \
        if (r_ != VK_SUCCESS) throw std::runtime_error(std::string("Vulkan error ") + std::to_string(r_) + " at " #x); \
    } while (0)

constexpr uint32_t kPushSize = 128;

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* map = nullptr;
};

class VulkanDevice : public Device {
public:
    static constexpr int kMaxPipes = 16;
    static constexpr int kDecodePipes = 4;
    static constexpr uint32_t kMaxBindings = 10;
    VulkanDevice(VkPhysicalDevice phys, const Logger& log);

    ~VulkanDevice() override {
        if (!dev_) return;
        vkDeviceWaitIdle(dev_);
        for (auto p : pipes_)
            if (p) vkDestroyPipeline(dev_, p, nullptr);
        for (auto p : decodePipes_)
            if (p) vkDestroyPipeline(dev_, p, nullptr);
        for (auto pl : pipeLayouts_)
            if (pl) vkDestroyPipelineLayout(dev_, pl, nullptr);
        for (auto dsl : setLayouts_)
            if (dsl) vkDestroyDescriptorSetLayout(dev_, dsl, nullptr);
        vkDestroyDevice(dev_, nullptr);
    }

    std::string name() const override { return name_ + " (Vulkan)"; }
    std::string codestreamTag() const override { return "vulk"; }
    const Logger& log() const { return log_; }
    std::unique_ptr<EncoderSlot> createSlot(const FrameLayout& L, const EncodeSettings& s) override;
    uint64_t slotBytes(const FrameLayout& L, const EncodeSettings& s) const override;
    // Unified-memory single-queue GPUs (e.g. Apple Silicon / MoltenVK) have no separate
    // PCIe transfer stage: 2 frames in flight saturate the GPU without adding a third
    // frame's working set to the shared cache and unified memory bus.
    int defaultSlots() const override { return (umaInput_ && numQueues_ == 1) ? 2 : 3; }
    // Decoding (vk_decode.cpp)
    bool canDecode() const override { return true; }
    std::unique_ptr<DecoderSlot> createDecoderSlot(const FrameLayout& L, const DecodeSettings& s) override;
    uint64_t decoderSlotBytes(const FrameLayout& L, const DecodeSettings& s) const override {
        uint64_t total = gpuDecoderSlotBytes(L, s);
        int w, h;
        decodedSize(L, s.reduce, w, h);
        // On unified-memory GPUs host-visible buffers come from the same device-local heap;
        // when umaInput_ is active, the decoder reads/writes those directly without device copies.
        if (!umaInput_) {
            if (hostCachedOnDeviceHeap_) total += (uint64_t)w * h * 6 + 64;
            if (hostCoherentOnDeviceHeap_) total += 4ull << 20;
        }
        return total;
    }
    // The decoder's pipelines, made when the first decode slot asks for them.
    VkPipeline decodePipe(int which);
    uint32_t decodePipeBindings(int which) const { return which == 0 ? 4u : 2u; }
    // The largest device-local heap: its size, and (with VK_EXT_memory_budget) how much of
    // the driver's budget for this process is still unused plus this process's own usage.
    DeviceMemory memory() const override {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
        if (budgetExt_) mp.pNext = &bud;
        vkGetPhysicalDeviceMemoryProperties2(phys_, &mp);
        DeviceMemory m;
        uint32_t heap = UINT32_MAX;
        for (uint32_t h = 0; h < mp.memoryProperties.memoryHeapCount; ++h) {
            const VkMemoryHeap& mh = mp.memoryProperties.memoryHeaps[h];
            if ((mh.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && mh.size > m.total) {
                m.total = mh.size;
                heap = h;
            }
        }
        if (budgetExt_ && heap != UINT32_MAX) {
            m.budgeted = true;
            m.usageKnown = true;
            m.used = bud.heapUsage[heap];
            m.available = bud.heapBudget[heap] > bud.heapUsage[heap] ? bud.heapBudget[heap] - bud.heapUsage[heap] : 0;
        }
        return m;
    }

    VkDevice dev_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_;
    struct Queue {
        VkQueue q = VK_NULL_HANDLE;
        uint32_t family = 0;
        std::mutex m;
        Queue() = default;
        Queue(Queue&& o) noexcept : q(o.q), family(o.family) {}
    };
    std::deque<Queue> queues_, xferQueues_;
    uint32_t family_ = 0, xferFamily_ = 0, numQueues_ = 1, numXfer_ = 1, numComputeFamilies_ = 1;
    std::atomic<uint32_t> nextQueue_{0};
    VkDescriptorSetLayout setLayouts_[kMaxBindings + 1] = {};
    VkPipelineLayout pipeLayouts_[kMaxBindings + 1] = {};
    VkPipeline pipes_[kMaxPipes] = {};  // the encoder's
    uint32_t pipeBindings_[kMaxPipes] = {};
    VkPipeline decodePipes_[kDecodePipes] = {};
    std::mutex decodeMutex_;
    float timestampPeriod_ = 1;
    uint32_t timestampValidBits_ = 0;
    uint32_t driverId_ = 0;
    uint32_t maxStorageBufferRange_ = 128u << 20;
    uint32_t deviceHeap_ = UINT32_MAX;
    bool timestamps_ = true;
    bool budgetExt_ = false;
    bool hostCoherentOnDeviceHeap_ = false;
    bool hostCachedOnDeviceHeap_ = false;
    bool umaInput_ = false;
    bool flushFreeOnRelease_ = false;
    mutable std::atomic<bool> timestampWarned_{false};
    VkPhysicalDeviceMemoryProperties memProps_;

    bool readTimestamps(const uint64_t* ts, size_t count, double wallMs, double* outMs) const {
        if (decodeVulkanTimestamps(ts, count, timestampValidBits_, timestampPeriod_, wallMs, outMs)) return true;
        if (timestamps_ && log_ && !timestampWarned_.exchange(true))
            log_(LogLevel::Warning,
                 "vulkan: GPU timestamps were non-monotonic or out of range; using wall-clock timing only");
        return false;
    }

    void ensureLayout(uint32_t count) {
        if (setLayouts_[count]) return;
        std::vector<VkDescriptorSetLayoutBinding> binds(count);
        for (uint32_t i = 0; i < count; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = count;
        dslci.pBindings = binds.data();
        VKCHECK(vkCreateDescriptorSetLayout(dev_, &dslci, nullptr, &setLayouts_[count]));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, kPushSize};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &setLayouts_[count];
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        VKCHECK(vkCreatePipelineLayout(dev_, &plci, nullptr, &pipeLayouts_[count]));
    }

    VkDescriptorPool createDescriptorPool(uint32_t maxSets, uint32_t maxStorageBuffers) const {
        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, maxStorageBuffers};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = maxSets;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VKCHECK(vkCreateDescriptorPool(dev_, &dpci, nullptr, &pool));
        return pool;
    }

    VkDescriptorSet allocSet(VkDescriptorPool pool, uint32_t count) const {
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &setLayouts_[count];
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VKCHECK(vkAllocateDescriptorSets(dev_, &dsai, &ds));
        return ds;
    }

    void writeSet(VkDescriptorSet ds, std::initializer_list<const Buffer*> bufs) const {
        VkDescriptorBufferInfo infos[kMaxBindings];
        VkWriteDescriptorSet writes[kMaxBindings];
        uint32_t i = 0;
        for (const Buffer* b : bufs) {
            if (b->size > maxStorageBufferRange_)
                throw std::runtime_error(name_ + ": storage buffer (" + std::to_string(b->size) +
                                         " bytes) exceeds maxStorageBufferRange (" +
                                         std::to_string(maxStorageBufferRange_) + " bytes)");
            infos[i] = VkDescriptorBufferInfo{b->buf, 0, b->size};
            writes[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
            ++i;
        }
        vkUpdateDescriptorSets(dev_, i, writes, 0, nullptr);
    }

    VkDescriptorSet makeSet(VkDescriptorPool pool, std::initializer_list<const Buffer*> bufs) const {
        VkDescriptorSet ds = allocSet(pool, (uint32_t)bufs.size());
        writeSet(ds, bufs);
        return ds;
    }

    Buffer createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags want,
                        VkMemoryPropertyFlags fallback = 0, bool storage = true,
                        uint32_t ownerFamily = UINT32_MAX, uint32_t secondFamily = UINT32_MAX) {
        Buffer b;
        b.size = size;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = size;
        const uint32_t f0 = ownerFamily == UINT32_MAX ? family_ : ownerFamily;
        const uint32_t f1 = secondFamily == UINT32_MAX ? (ownerFamily == UINT32_MAX ? xferFamily_ : f0) : secondFamily;
        const uint32_t fams[2] = {f0, f1};
        if (f1 != f0) {
            bci.sharingMode = VK_SHARING_MODE_CONCURRENT;
            bci.queueFamilyIndexCount = 2;
            bci.pQueueFamilyIndices = fams;
        }
        bci.usage = usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    (storage ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : 0);
        // Running out of memory is a soft failure: the pipeline runs with fewer frames in
        // flight. Nothing of this buffer is left behind.
        auto outOfMemory = [&](VkResult r, const char* kind) {
            if (r != VK_ERROR_OUT_OF_DEVICE_MEMORY && r != VK_ERROR_OUT_OF_HOST_MEMORY) return false;
            if (b.buf) vkDestroyBuffer(dev_, b.buf, nullptr);
            throw DeviceOutOfMemory(std::string("cannot allocate ") + std::to_string(size >> 20) + " MiB of " + kind);
        };
        VkResult r = vkCreateBuffer(dev_, &bci, nullptr, &b.buf);
        outOfMemory(r, "host memory");
        VKCHECK(r);
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev_, b.buf, &req);
        uint32_t type = findType(req.memoryTypeBits, want);
        if (type == UINT32_MAX && fallback) type = findType(req.memoryTypeBits, fallback);
        if (type == UINT32_MAX) throw std::runtime_error("no suitable memory type");
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        r = vkAllocateMemory(dev_, &mai, nullptr, &b.mem);
        outOfMemory(r, (memProps_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                           ? "device memory"
                           : "host-visible memory");
        VKCHECK(r);
        VKCHECK(vkBindBufferMemory(dev_, b.buf, b.mem, 0));
        if (memProps_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            VKCHECK(vkMapMemory(dev_, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
        return b;
    }
    void destroy(Buffer& b) {
        if (b.map) vkUnmapMemory(dev_, b.mem);
        if (b.buf) vkDestroyBuffer(dev_, b.buf, nullptr);
        if (b.mem) vkFreeMemory(dev_, b.mem, nullptr);
        b = Buffer{};
    }
    void destroyBuffers(std::initializer_list<Buffer*> bufs) {
        for (Buffer* b : bufs) destroy(*b);
    }

    uint32_t findType(uint32_t bits, VkMemoryPropertyFlags want) {
        for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (memProps_.memoryTypes[i].propertyFlags & want) == want) return i;
        return UINT32_MAX;
    }
    VkPipeline makePipe(const uint32_t* code, size_t size, uint32_t numBindings, bool needSubgroup32) {
        ensureLayout(numBindings);
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = size;
        smci.pCode = code;
        VkShaderModule mod;
        VKCHECK(vkCreateShaderModule(dev_, &smci, nullptr, &mod));
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        rss.requiredSubgroupSize = 32;
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        if (needSubgroup32 && forceSubgroup32_) {
            cpci.stage.pNext = &rss;
            cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        }
        cpci.layout = pipeLayouts_[numBindings];
        VkPipeline p;
        VKCHECK(vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &cpci, nullptr, &p));
        vkDestroyShaderModule(dev_, mod, nullptr);
        return p;
    }

private:
    std::string name_;
    bool forceSubgroup32_ = false;
    Logger log_;
};

constexpr VkMemoryPropertyFlags kDevLocal = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
constexpr VkMemoryPropertyFlags kHostCoherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr VkMemoryPropertyFlags kHostCached =
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

}  // namespace gail
