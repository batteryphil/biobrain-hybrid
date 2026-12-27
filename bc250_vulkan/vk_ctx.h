#pragma once
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#define VK_CHK(x) do { \
    VkResult _r = (x); \
    if (_r != VK_SUCCESS) { \
        fprintf(stderr, "[VK FATAL] err=%d at %s:%d\n", (int)_r, __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

struct VkBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr; // non-null if host-visible
};

struct VkPipe {
    VkShaderModule sm = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    uint32_t n_bindings = 0;
    uint32_t pc_size = 0;
};

struct VkCtx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    uint32_t qfi = 0;
    VkPhysicalDeviceMemoryProperties mp{};
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkBuf staging{};
    bool recording = false;
    uint32_t dispatches_in_cb = 0;
    uint64_t total_vram_alloc = 0;
    std::string spv_dir;
    std::unordered_map<std::string, VkPipe> pipes;

    void init(const std::string& shader_dir, VkDeviceSize staging_bytes = 256ULL * 1024 * 1024) {
        spv_dir = shader_dir;
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &ai;
        VK_CHK(vkCreateInstance(&ici, nullptr, &inst));

        uint32_t ndev = 0;
        vkEnumeratePhysicalDevices(inst, &ndev, nullptr);
        if (ndev == 0) { fprintf(stderr, "No Vulkan devices found!\n"); exit(1); }
        std::vector<VkPhysicalDevice> devs(ndev);
        vkEnumeratePhysicalDevices(inst, &ndev, devs.data());
        phys = devs[0];
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(phys, &props);
        fprintf(stderr, "[VkCtx] Device: %s (Vulkan %u.%u.%u)\n", props.deviceName,
            VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion));

        uint32_t nqf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(nqf);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qfs.data());
        qfi = 0;
        for (uint32_t i = 0; i < nqf; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfi; qci.queueCount = 1; qci.pQueuePriorities = &prio;

        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        f12.shaderFloat16 = VK_TRUE;
        f12.shaderInt8 = VK_TRUE;
        f12.storageBuffer8BitAccess = VK_TRUE;
        f12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        f11.pNext = &f12;
        f11.storageBuffer16BitAccess = VK_TRUE;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &f11;
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        VK_CHK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qfi, 0, &q);
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = qfi;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_CHK(vkCreateCommandPool(dev, &cpci, nullptr, &cmd_pool));

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmd_pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        VK_CHK(vkAllocateCommandBuffers(dev, &cbai, &cb));

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 262144};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpci.maxSets = 32768; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        VK_CHK(vkCreateDescriptorPool(dev, &dpci, nullptr, &desc_pool));

        staging = alloc_buf(staging_bytes, true);
    }

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) return i;
        fprintf(stderr, "[VkCtx] No memory type for req=0x%x\n", req); exit(1);
    }

    VkBuf alloc_buf(VkDeviceSize sz, bool host_visible = false) {
        if (sz < 16) sz = 16;
        // Align up to 16 bytes for vec4 loads
        sz = (sz + 15ULL) & ~15ULL;
        VkBuf b{};
        b.size = sz;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VK_CHK(vkCreateBuffer(dev, &bci, nullptr, &b.buf));
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        VkMemoryPropertyFlags req = host_visible
            ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = find_mem(mr.memoryTypeBits, req);
        VK_CHK(vkAllocateMemory(dev, &mai, nullptr, &b.mem));
        VK_CHK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        if (host_visible) {
            VK_CHK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped));
        } else {
            total_vram_alloc += mr.size;
        }
        return b;
    }

    void free_buf(VkBuf& b) {
        if (b.buf) { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
        if (b.mem) { vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
        b.mapped = nullptr; b.size = 0;
    }

    const VkPipe& load_pipe(const std::string& name, uint32_t n_bindings, uint32_t pc_size) {
        auto it = pipes.find(name);
        if (it != pipes.end()) return it->second;
        std::string path = spv_dir + "/" + name + ".spv";
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { fprintf(stderr, "[VkCtx] Missing shader: %s\n", path.c_str()); exit(1); }
        size_t sz = (size_t)f.tellg();
        std::vector<uint32_t> spv(sz / 4);
        f.seekg(0); f.read((char*)spv.data(), sz);

        VkPipe p{};
        p.n_bindings = n_bindings;
        p.pc_size = pc_size;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = sz; smci.pCode = spv.data();
        VK_CHK(vkCreateShaderModule(dev, &smci, nullptr, &p.sm));

        std::vector<VkDescriptorSetLayoutBinding> bnd(n_bindings);
        for (uint32_t i = 0; i < n_bindings; ++i) {
            bnd[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = n_bindings; dslci.pBindings = bnd.data();
        VK_CHK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &p.dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &p.dsl;
        if (pc_size > 0) { plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr; }
        VK_CHK(vkCreatePipelineLayout(dev, &plci, nullptr, &p.pl));

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, p.sm, "main", nullptr};
        cpci.layout = p.pl;
        VK_CHK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe));

        pipes[name] = p;
        return pipes[name];
    }

    void begin() {
        if (recording) return;
        VK_CHK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHK(vkBeginCommandBuffer(cb, &bi));
        recording = true;
        dispatches_in_cb = 0;
    }

    void barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void submit_and_wait() {
        if (!recording) return;
        VK_CHK(vkEndCommandBuffer(cb));
        recording = false;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &cb;
        VK_CHK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
        VK_CHK(vkQueueWaitIdle(q));
        VK_CHK(vkResetDescriptorPool(dev, desc_pool, 0));
        dispatches_in_cb = 0;
    }

    void flush_if_heavy(uint32_t max_dispatches = 64) {
        if (recording && dispatches_in_cb >= max_dispatches) {
            submit_and_wait();
        }
    }

    void zero_buf(const VkBuf& b, VkDeviceSize offset = 0, VkDeviceSize len = VK_WHOLE_SIZE) {
        begin();
        vkCmdFillBuffer(cb, b.buf, offset, len, 0);
        barrier();
    }

    void copy_buf(const VkBuf& src, const VkBuf& dst, VkDeviceSize sz, VkDeviceSize src_off = 0, VkDeviceSize dst_off = 0) {
        begin();
        VkBufferCopy reg{src_off, dst_off, sz};
        vkCmdCopyBuffer(cb, src.buf, dst.buf, 1, &reg);
        barrier();
    }

    void upload(const VkBuf& dst, const void* host_src, VkDeviceSize sz, VkDeviceSize dst_off = 0) {
        submit_and_wait();
        VkDeviceSize done = 0;
        while (done < sz) {
            VkDeviceSize chunk = std::min(sz - done, staging.size);
            memcpy(staging.mapped, (const char*)host_src + done, chunk);
            copy_buf(staging, dst, chunk, 0, dst_off + done);
            submit_and_wait();
            done += chunk;
        }
    }

    void download(void* host_dst, const VkBuf& src, VkDeviceSize sz, VkDeviceSize src_off = 0) {
        submit_and_wait();
        VkDeviceSize done = 0;
        while (done < sz) {
            VkDeviceSize chunk = std::min(sz - done, staging.size);
            copy_buf(src, staging, chunk, src_off + done, 0);
            submit_and_wait();
            memcpy((char*)host_dst + done, staging.mapped, chunk);
            done += chunk;
        }
    }

    struct Slice {
        VkBuffer buf;
        VkDeviceSize off;
        VkDeviceSize sz;
        Slice() : buf(VK_NULL_HANDLE), off(0), sz(0) {}
        Slice(const VkBuf& b) : buf(b.buf), off(0), sz(b.size) {}
        Slice(const VkBuf& b, VkDeviceSize o, VkDeviceSize s) : buf(b.buf), off(o), sz(s) {}
    };

    void dispatch(const std::string& name, const std::vector<Slice>& bufs,
                  const void* pc, uint32_t pc_size, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1,
                  bool add_barrier = true) {
        if (gx == 0 || gy == 0 || gz == 0) return;
        flush_if_heavy(256); // Ring-safe periodic flush (~0.15s per submit, minimal stalls)
        begin();
        const VkPipe& p = load_pipe(name, (uint32_t)bufs.size(), pc_size);
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = desc_pool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &p.dsl;
        VkDescriptorSet ds;
        VK_CHK(vkAllocateDescriptorSets(dev, &dsai, &ds));

        std::vector<VkDescriptorBufferInfo> dbis(bufs.size());
        std::vector<VkWriteDescriptorSet> wds(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            dbis[i] = {bufs[i].buf, bufs[i].off, bufs[i].sz};
            wds[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, (uint32_t)i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbis[i], nullptr};
        }
        vkUpdateDescriptorSets(dev, (uint32_t)wds.size(), wds.data(), 0, nullptr);

        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0, 1, &ds, 0, nullptr);
        if (pc && pc_size > 0) vkCmdPushConstants(cb, p.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size, pc);
        vkCmdDispatch(cb, gx, gy, gz);
        dispatches_in_cb++;
        if (add_barrier) barrier();
    }
};
