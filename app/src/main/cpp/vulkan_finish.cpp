#include "vulkan_finish.h"

#if !defined(__ANDROID__)

namespace r17isp {

struct VulkanYuvBackend::Impl {};

VulkanYuvBackend::VulkanYuvBackend() : impl_(nullptr), ready_(false) {}
VulkanYuvBackend::~VulkanYuvBackend() = default;

bool VulkanYuvBackend::processStrip(float*, const float*, int32_t, int32_t, int32_t, float, float, float, float, float) {
    return false;
}

void VulkanYuvBackend::releaseTransientBuffers() {}

} // namespace r17isp

#else // __ANDROID__

#include "shaders/yuv_finish_spv.h"

#include <android/log.h>
#include <dlfcn.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#define VK_LOG_TAG "Redmi17Vulkan"
#define VK_LOGI(...) __android_log_print(ANDROID_LOG_INFO, VK_LOG_TAG, __VA_ARGS__)
#define VK_LOGW(...) __android_log_print(ANDROID_LOG_WARN, VK_LOG_TAG, __VA_ARGS__)

namespace r17isp {

namespace {

struct PushParams {
    int32_t width;
    int32_t height;
    int32_t radius;
    int32_t stepSize;
    float invChromaSigma2;
    float lumaStrength;
    int32_t doLuma;
    float shadowInvC2;
    float chromaEdgeWeight;
};

static_assert(sizeof(PushParams) == 36, "PushParams must match GLSL push_constant layout");

} // namespace

struct VulkanYuvBackend::Impl {
    std::mutex mutex;
    void* lib = nullptr;

    PFN_vkGetInstanceProcAddr pfnGetInstanceProcAddr = nullptr;
    PFN_vkCreateInstance pfnCreateInstance = nullptr;
    PFN_vkDestroyInstance pfnDestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices pfnEnumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties pfnGetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties pfnGetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties pfnGetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkCreateDevice pfnCreateDevice = nullptr;
    PFN_vkGetDeviceProcAddr pfnGetDeviceProcAddr = nullptr;

    PFN_vkDestroyDevice pfnDestroyDevice = nullptr;
    PFN_vkGetDeviceQueue pfnGetDeviceQueue = nullptr;
    PFN_vkCreateBuffer pfnCreateBuffer = nullptr;
    PFN_vkDestroyBuffer pfnDestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements pfnGetBufferMemoryRequirements = nullptr;
    PFN_vkAllocateMemory pfnAllocateMemory = nullptr;
    PFN_vkFreeMemory pfnFreeMemory = nullptr;
    PFN_vkBindBufferMemory pfnBindBufferMemory = nullptr;
    PFN_vkMapMemory pfnMapMemory = nullptr;
    PFN_vkUnmapMemory pfnUnmapMemory = nullptr;
    PFN_vkCreateShaderModule pfnCreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule pfnDestroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout pfnCreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout pfnDestroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout pfnCreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout pfnDestroyPipelineLayout = nullptr;
    PFN_vkCreateComputePipelines pfnCreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline pfnDestroyPipeline = nullptr;
    PFN_vkCreateDescriptorPool pfnCreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool pfnDestroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets pfnAllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets pfnUpdateDescriptorSets = nullptr;
    PFN_vkCreateCommandPool pfnCreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool pfnDestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers pfnAllocateCommandBuffers = nullptr;
    PFN_vkResetCommandBuffer pfnResetCommandBuffer = nullptr;
    PFN_vkBeginCommandBuffer pfnBeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer pfnEndCommandBuffer = nullptr;
    PFN_vkCmdBindPipeline pfnCmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets pfnCmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants pfnCmdPushConstants = nullptr;
    PFN_vkCmdPipelineBarrier pfnCmdPipelineBarrier = nullptr;
    PFN_vkCmdDispatch pfnCmdDispatch = nullptr;
    PFN_vkQueueSubmit pfnQueueSubmit = nullptr;
    PFN_vkQueueWaitIdle pfnQueueWaitIdle = nullptr;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physDev = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memProps{};
    uint32_t queueFamilyIndex = 0;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;

    VkShaderModule shader = VK_NULL_HANDLE;
    VkDescriptorSetLayout descLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkDescriptorSet descSets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE}; // [0]: A->B, [1]: B->A
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmdBuf = VK_NULL_HANDLE;

    VkBuffer buf[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceMemory mem[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    float* mapped[2] = {nullptr, nullptr};
    VkDeviceSize bufCapacityBytes = 0;

    bool init() {
        lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            VK_LOGW("libvulkan.so unavailable; using CPU ISP backend");
            return false;
        }
        pfnGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
            dlsym(lib, "vkGetInstanceProcAddr"));
        if (!pfnGetInstanceProcAddr) {
            VK_LOGW("vkGetInstanceProcAddr missing");
            return false;
        }
        pfnCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(
            pfnGetInstanceProcAddr(nullptr, "vkCreateInstance"));
        if (!pfnCreateInstance) return false;

        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "Redmi17Cam";
        appInfo.applicationVersion = VK_MAKE_VERSION(0, 3, 0);
        appInfo.pEngineName = "Redmi17ISP";
        appInfo.engineVersion = VK_MAKE_VERSION(0, 3, 0);
        appInfo.apiVersion = VK_API_VERSION_1_1;

        VkInstanceCreateInfo instInfo{};
        instInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        instInfo.pApplicationInfo = &appInfo;

        if (pfnCreateInstance(&instInfo, nullptr, &instance) != VK_SUCCESS) {
            VK_LOGW("vkCreateInstance failed");
            return false;
        }

#define LOAD_INST(fn)                                                                \
    pfn##fn = reinterpret_cast<PFN_vk##fn>(pfnGetInstanceProcAddr(instance, "vk" #fn)); \
    if (!pfn##fn) return false

        LOAD_INST(DestroyInstance);
        LOAD_INST(EnumeratePhysicalDevices);
        LOAD_INST(GetPhysicalDeviceProperties);
        LOAD_INST(GetPhysicalDeviceQueueFamilyProperties);
        LOAD_INST(GetPhysicalDeviceMemoryProperties);
        LOAD_INST(CreateDevice);
        LOAD_INST(GetDeviceProcAddr);
#undef LOAD_INST

        uint32_t devCount = 0;
        if (pfnEnumeratePhysicalDevices(instance, &devCount, nullptr) != VK_SUCCESS || devCount == 0) {
            VK_LOGW("No Vulkan physical devices found");
            return false;
        }
        VkPhysicalDevice devs[8];
        devCount = std::min(devCount, 8u);
        if (pfnEnumeratePhysicalDevices(instance, &devCount, devs) != VK_SUCCESS) return false;

        bool found = false;
        for (uint32_t i = 0; i < devCount && !found; ++i) {
            uint32_t qCount = 0;
            pfnGetPhysicalDeviceQueueFamilyProperties(devs[i], &qCount, nullptr);
            if (qCount == 0) continue;
            VkQueueFamilyProperties qProps[16];
            qCount = std::min(qCount, 16u);
            pfnGetPhysicalDeviceQueueFamilyProperties(devs[i], &qCount, qProps);
            for (uint32_t q = 0; q < qCount; ++q) {
                if (qProps[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    physDev = devs[i];
                    queueFamilyIndex = q;
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            VK_LOGW("No Vulkan compute queue found");
            return false;
        }

        VkPhysicalDeviceProperties devProps{};
        pfnGetPhysicalDeviceProperties(physDev, &devProps);
        pfnGetPhysicalDeviceMemoryProperties(physDev, &memProps);

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qInfo{};
        qInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qInfo.queueFamilyIndex = queueFamilyIndex;
        qInfo.queueCount = 1;
        qInfo.pQueuePriorities = &prio;

        VkDeviceCreateInfo devInfo{};
        devInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        devInfo.queueCreateInfoCount = 1;
        devInfo.pQueueCreateInfos = &qInfo;

        if (pfnCreateDevice(physDev, &devInfo, nullptr, &device) != VK_SUCCESS) {
            VK_LOGW("vkCreateDevice failed");
            return false;
        }

#define LOAD_DEV(fn)                                                              \
    pfn##fn = reinterpret_cast<PFN_vk##fn>(pfnGetDeviceProcAddr(device, "vk" #fn)); \
    if (!pfn##fn) return false

        LOAD_DEV(DestroyDevice);
        LOAD_DEV(GetDeviceQueue);
        LOAD_DEV(CreateBuffer);
        LOAD_DEV(DestroyBuffer);
        LOAD_DEV(GetBufferMemoryRequirements);
        LOAD_DEV(AllocateMemory);
        LOAD_DEV(FreeMemory);
        LOAD_DEV(BindBufferMemory);
        LOAD_DEV(MapMemory);
        LOAD_DEV(UnmapMemory);
        LOAD_DEV(CreateShaderModule);
        LOAD_DEV(DestroyShaderModule);
        LOAD_DEV(CreateDescriptorSetLayout);
        LOAD_DEV(DestroyDescriptorSetLayout);
        LOAD_DEV(CreatePipelineLayout);
        LOAD_DEV(DestroyPipelineLayout);
        LOAD_DEV(CreateComputePipelines);
        LOAD_DEV(DestroyPipeline);
        LOAD_DEV(CreateDescriptorPool);
        LOAD_DEV(DestroyDescriptorPool);
        LOAD_DEV(AllocateDescriptorSets);
        LOAD_DEV(UpdateDescriptorSets);
        LOAD_DEV(CreateCommandPool);
        LOAD_DEV(DestroyCommandPool);
        LOAD_DEV(AllocateCommandBuffers);
        LOAD_DEV(ResetCommandBuffer);
        LOAD_DEV(BeginCommandBuffer);
        LOAD_DEV(EndCommandBuffer);
        LOAD_DEV(CmdBindPipeline);
        LOAD_DEV(CmdBindDescriptorSets);
        LOAD_DEV(CmdPushConstants);
        LOAD_DEV(CmdPipelineBarrier);
        LOAD_DEV(CmdDispatch);
        LOAD_DEV(QueueSubmit);
        LOAD_DEV(QueueWaitIdle);
#undef LOAD_DEV

        pfnGetDeviceQueue(device, queueFamilyIndex, 0, &queue);

        VkShaderModuleCreateInfo smInfo{};
        smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smInfo.codeSize = sizeof(kYuvFinishSpv);
        smInfo.pCode = kYuvFinishSpv;
        if (pfnCreateShaderModule(device, &smInfo, nullptr, &shader) != VK_SUCCESS) {
            VK_LOGW("vkCreateShaderModule failed");
            return false;
        }

        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo dslInfo{};
        dslInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslInfo.bindingCount = 2;
        dslInfo.pBindings = bindings;
        if (pfnCreateDescriptorSetLayout(device, &dslInfo, nullptr, &descLayout) != VK_SUCCESS) {
            return false;
        }

        VkPushConstantRange pcRange{};
        pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcRange.offset = 0;
        pcRange.size = sizeof(PushParams);

        VkPipelineLayoutCreateInfo plInfo{};
        plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plInfo.setLayoutCount = 1;
        plInfo.pSetLayouts = &descLayout;
        plInfo.pushConstantRangeCount = 1;
        plInfo.pPushConstantRanges = &pcRange;
        if (pfnCreatePipelineLayout(device, &plInfo, nullptr, &pipeLayout) != VK_SUCCESS) {
            return false;
        }

        VkComputePipelineCreateInfo cpInfo{};
        cpInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpInfo.stage.module = shader;
        cpInfo.stage.pName = "main";
        cpInfo.layout = pipeLayout;
        if (pfnCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpInfo, nullptr, &pipeline) != VK_SUCCESS) {
            VK_LOGW("vkCreateComputePipelines failed");
            return false;
        }

        VkDescriptorPoolSize poolSize{};
        poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        poolSize.descriptorCount = 4;

        VkDescriptorPoolCreateInfo dpInfo{};
        dpInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpInfo.maxSets = 2;
        dpInfo.poolSizeCount = 1;
        dpInfo.pPoolSizes = &poolSize;
        if (pfnCreateDescriptorPool(device, &dpInfo, nullptr, &descPool) != VK_SUCCESS) {
            return false;
        }

        VkDescriptorSetLayout layouts[2] = {descLayout, descLayout};
        VkDescriptorSetAllocateInfo dsAlloc{};
        dsAlloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsAlloc.descriptorPool = descPool;
        dsAlloc.descriptorSetCount = 2;
        dsAlloc.pSetLayouts = layouts;
        if (pfnAllocateDescriptorSets(device, &dsAlloc, descSets) != VK_SUCCESS) {
            return false;
        }

        VkCommandPoolCreateInfo cmdPoolInfo{};
        cmdPoolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cmdPoolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cmdPoolInfo.queueFamilyIndex = queueFamilyIndex;
        if (pfnCreateCommandPool(device, &cmdPoolInfo, nullptr, &cmdPool) != VK_SUCCESS) {
            return false;
        }

        VkCommandBufferAllocateInfo cmdAlloc{};
        cmdAlloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cmdAlloc.commandPool = cmdPool;
        cmdAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cmdAlloc.commandBufferCount = 1;
        if (pfnAllocateCommandBuffers(device, &cmdAlloc, &cmdBuf) != VK_SUCCESS) {
            return false;
        }

        VK_LOGI("Vulkan compute ready: %s (API %u.%u.%u)",
                devProps.deviceName,
                VK_VERSION_MAJOR(devProps.apiVersion),
                VK_VERSION_MINOR(devProps.apiVersion),
                VK_VERSION_PATCH(devProps.apiVersion));
        return true;
    }

    int32_t findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags required) const {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((typeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags & required) == required) {
                return static_cast<int32_t>(i);
            }
        }
        return -1;
    }

    void freeBuffersLocked() {
        for (int i = 0; i < 2; ++i) {
            if (mapped[i] && device && pfnUnmapMemory) {
                pfnUnmapMemory(device, mem[i]);
                mapped[i] = nullptr;
            }
            if (buf[i] != VK_NULL_HANDLE && device && pfnDestroyBuffer) {
                pfnDestroyBuffer(device, buf[i], nullptr);
                buf[i] = VK_NULL_HANDLE;
            }
            if (mem[i] != VK_NULL_HANDLE && device && pfnFreeMemory) {
                pfnFreeMemory(device, mem[i], nullptr);
                mem[i] = VK_NULL_HANDLE;
            }
        }
        bufCapacityBytes = 0;
    }

    bool ensureBuffersLocked(VkDeviceSize bytesNeeded) {
        if (bufCapacityBytes >= bytesNeeded && mapped[0] && mapped[1]) {
            return true;
        }
        freeBuffersLocked();

        for (int i = 0; i < 2; ++i) {
            VkBufferCreateInfo bInfo{};
            bInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bInfo.size = bytesNeeded;
            bInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            if (pfnCreateBuffer(device, &bInfo, nullptr, &buf[i]) != VK_SUCCESS) {
                freeBuffersLocked();
                return false;
            }

            VkMemoryRequirements req{};
            pfnGetBufferMemoryRequirements(device, buf[i], &req);
            const VkMemoryPropertyFlags flags =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            const int32_t memIdx = findMemoryType(req.memoryTypeBits, flags);
            if (memIdx < 0) {
                freeBuffersLocked();
                return false;
            }

            VkMemoryAllocateInfo aInfo{};
            aInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            aInfo.allocationSize = req.size;
            aInfo.memoryTypeIndex = static_cast<uint32_t>(memIdx);
            if (pfnAllocateMemory(device, &aInfo, nullptr, &mem[i]) != VK_SUCCESS) {
                freeBuffersLocked();
                return false;
            }
            if (pfnBindBufferMemory(device, buf[i], mem[i], 0) != VK_SUCCESS) {
                freeBuffersLocked();
                return false;
            }
            void* ptr = nullptr;
            if (pfnMapMemory(device, mem[i], 0, bytesNeeded, 0, &ptr) != VK_SUCCESS || !ptr) {
                freeBuffersLocked();
                return false;
            }
            mapped[i] = static_cast<float*>(ptr);
        }

        // Bind descSets[0]: buf[0] -> buf[1], descSets[1]: buf[1] -> buf[0].
        VkDescriptorBufferInfo info0{buf[0], 0, bytesNeeded};
        VkDescriptorBufferInfo info1{buf[1], 0, bytesNeeded};
        VkWriteDescriptorSet writes[4]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = descSets[0];
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].pBufferInfo = &info0;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = descSets[0];
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &info1;

        writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2].dstSet = descSets[1];
        writes[2].dstBinding = 0;
        writes[2].descriptorCount = 1;
        writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[2].pBufferInfo = &info1;

        writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[3].dstSet = descSets[1];
        writes[3].dstBinding = 1;
        writes[3].descriptorCount = 1;
        writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[3].pBufferInfo = &info0;

        pfnUpdateDescriptorSets(device, 4, writes, 0, nullptr);
        bufCapacityBytes = bytesNeeded;
        return true;
    }

    ~Impl() {
        freeBuffersLocked();
        if (device) {
            if (cmdPool && pfnDestroyCommandPool) pfnDestroyCommandPool(device, cmdPool, nullptr);
            if (descPool && pfnDestroyDescriptorPool) pfnDestroyDescriptorPool(device, descPool, nullptr);
            if (pipeline && pfnDestroyPipeline) pfnDestroyPipeline(device, pipeline, nullptr);
            if (pipeLayout && pfnDestroyPipelineLayout) pfnDestroyPipelineLayout(device, pipeLayout, nullptr);
            if (descLayout && pfnDestroyDescriptorSetLayout) pfnDestroyDescriptorSetLayout(device, descLayout, nullptr);
            if (shader && pfnDestroyShaderModule) pfnDestroyShaderModule(device, shader, nullptr);
            if (pfnDestroyDevice) pfnDestroyDevice(device, nullptr);
        }
        if (instance && pfnDestroyInstance) {
            pfnDestroyInstance(instance, nullptr);
        }
        if (lib) {
            dlclose(lib);
        }
    }
};

VulkanYuvBackend::VulkanYuvBackend() : impl_(new Impl()) {
    ready_ = impl_->init();
    if (!ready_) {
        delete impl_;
        impl_ = nullptr;
    }
}

VulkanYuvBackend::~VulkanYuvBackend() {
    delete impl_;
    impl_ = nullptr;
    ready_ = false;
}

void VulkanYuvBackend::releaseTransientBuffers() {
    if (!ready_ || !impl_) return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->freeBuffersLocked();
}

bool VulkanYuvBackend::processStrip(float* yuvInOut,
                                    const float* sigmaYMap,
                                    int32_t w,
                                    int32_t bufH,
                                    int32_t chromaPasses,
                                    float chromaSigma,
                                    float lumaStrength,
                                    float atrousLumaScale,
                                    float shadowChromaSigma,
                                    float chromaEdgeWeight) {
    if (!ready_ || !impl_ || !yuvInOut || !sigmaYMap || w <= 0 || bufH <= 0 || chromaPasses <= 0) {
        return false;
    }

    const size_t pixels = static_cast<size_t>(w) * static_cast<size_t>(bufH);
    const VkDeviceSize bytesNeeded = static_cast<VkDeviceSize>(pixels * 4u * sizeof(float));

    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->ensureBuffersLocked(bytesNeeded)) {
        return false;
    }

    // Pack interleaved (Y, U, V, sigmaY) into ping-pong buffer 0.
    float* dst0 = impl_->mapped[0];
    for (size_t i = 0; i < pixels; ++i) {
        dst0[i * 4 + 0] = yuvInOut[i * 3 + 0];
        dst0[i * 4 + 1] = yuvInOut[i * 3 + 1];
        dst0[i * 4 + 2] = yuvInOut[i * 3 + 2];
        dst0[i * 4 + 3] = sigmaYMap[i];
    }

    if (impl_->pfnResetCommandBuffer(impl_->cmdBuf, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (impl_->pfnBeginCommandBuffer(impl_->cmdBuf, &beginInfo) != VK_SUCCESS) return false;

    impl_->pfnCmdBindPipeline(impl_->cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeline);
    const uint32_t gx = static_cast<uint32_t>((w + 15) / 16);
    const uint32_t gy = static_cast<uint32_t>((bufH + 7) / 8);
    const float invChromaSigma2 = 1.f / (2.f * std::max(1e-4f, chromaSigma) * std::max(1e-4f, chromaSigma));

    int finalBufIdx = 0;
    int dispatchIdx = 0;
    for (int pass = 0; pass < chromaPasses; ++pass) {
        const int setIdx = (dispatchIdx & 1);
        finalBufIdx = 1 - setIdx;

        if (dispatchIdx > 0) {
            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            impl_->pfnCmdPipelineBarrier(
                impl_->cmdBuf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &barrier, 0, nullptr, 0, nullptr);
        }

        // Multi-scale À-Trous schedule (identical to CPU fallback):
        //   pass 0: radius=2, step=1 (dense 5x5)    -> fine luma + chroma
        //   pass 1: radius=4, step=2 (9x9 À-Trous)  -> medium-frequency shadow mottle luma + chroma
        //   pass 2: radius=6, step=3 (13x13 À-Trous)-> wide chroma cleanup (Night / Front)
        const int32_t step = pass + 1;
        PushParams pc{};
        pc.width = w;
        pc.height = bufH;
        pc.radius = step * 2;
        pc.stepSize = step;
        pc.invChromaSigma2 = invChromaSigma2;
        pc.lumaStrength = (pass == 0) ? lumaStrength : (lumaStrength * atrousLumaScale);
        pc.doLuma = ((pass == 0 && lumaStrength > 0.01f) ||
                     (pass == 1 && lumaStrength * atrousLumaScale > 0.01f)) ? 1 : 0;
        pc.shadowInvC2 = 0.f;
        pc.chromaEdgeWeight = chromaEdgeWeight;

        impl_->pfnCmdBindDescriptorSets(
            impl_->cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeLayout,
            0, 1, &impl_->descSets[setIdx], 0, nullptr);
        impl_->pfnCmdPushConstants(
            impl_->cmdBuf, impl_->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
            0, sizeof(PushParams), &pc);
        impl_->pfnCmdDispatch(impl_->cmdBuf, gx, gy, 1);
        ++dispatchIdx;
    }

    // Fused Stage 2b: aggressive shadow-only Cb/Cr cleanup inside the same GPU command buffer!
    if (shadowChromaSigma > 0.001f) {
        const float baseInvC2 = 1.f / (2.f * shadowChromaSigma * shadowChromaSigma);
        for (int sPass = 0; sPass < 2; ++sPass) {
            const int setIdx = (dispatchIdx & 1);
            finalBufIdx = 1 - setIdx;

            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            impl_->pfnCmdPipelineBarrier(
                impl_->cmdBuf,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 1, &barrier, 0, nullptr, 0, nullptr);

            const int32_t step = (sPass == 0) ? 2 : 3;
            PushParams pc{};
            pc.width = w;
            pc.height = bufH;
            pc.radius = step * 2;
            pc.stepSize = step;
            pc.invChromaSigma2 = 0.f;
            pc.lumaStrength = 0.f;
            pc.doLuma = 0;
            pc.shadowInvC2 = baseInvC2;
            pc.chromaEdgeWeight = chromaEdgeWeight;

            impl_->pfnCmdBindDescriptorSets(
                impl_->cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeLayout,
                0, 1, &impl_->descSets[setIdx], 0, nullptr);
            impl_->pfnCmdPushConstants(
                impl_->cmdBuf, impl_->pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                0, sizeof(PushParams), &pc);
            impl_->pfnCmdDispatch(impl_->cmdBuf, gx, gy, 1);
            ++dispatchIdx;
        }
    }

    if (impl_->pfnEndCommandBuffer(impl_->cmdBuf) != VK_SUCCESS) return false;

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &impl_->cmdBuf;
    if (impl_->pfnQueueSubmit(impl_->queue, 1, &submitInfo, VK_NULL_HANDLE) != VK_SUCCESS) return false;
    if (impl_->pfnQueueWaitIdle(impl_->queue) != VK_SUCCESS) return false;

    const float* outBuf = impl_->mapped[finalBufIdx];
    for (size_t i = 0; i < pixels; ++i) {
        yuvInOut[i * 3 + 0] = outBuf[i * 4 + 0];
        yuvInOut[i * 3 + 1] = outBuf[i * 4 + 1];
        yuvInOut[i * 3 + 2] = outBuf[i * 4 + 2];
    }
    return true;
}

} // namespace r17isp

#endif // __ANDROID__
