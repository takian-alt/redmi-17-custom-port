#pragma once

#include <cstdint>

namespace r17isp {

/**
 * Dynamic Vulkan 1.1+ compute backend for ARM Mali-G52 (Bifrost, Vulkan 1.3 on Redmi 17).
 * Loads libvulkan.so via dlopen at runtime so Linux host builds and non-Vulkan
 * devices run identically without link errors.
 *
 * Accelerates perceptual YUV chroma bilateral + noise-model-driven 5x5 luma
 * bilateral denoise in compact 64-row (+12 halo) vec4 strips (~11 MiB ping-pong peak).
 * Returns false on any Vulkan init/dispatch error so caller falls back cleanly to CPU.
 */
class VulkanYuvBackend {
public:
    VulkanYuvBackend();
    ~VulkanYuvBackend();

    VulkanYuvBackend(const VulkanYuvBackend&) = delete;
    VulkanYuvBackend& operator=(const VulkanYuvBackend&) = delete;

    bool isAvailable() const { return ready_; }

    // Runs chroma bilateral + noise-model-driven 5x5 luma denoise on a single strip.
    // yuvInOut: w * bufH * 3 float32 (interleaved Y, U, V)
    // sigmaYMap: w * bufH float32 (propagated perceptual luma noise sigma per pixel)
    bool processStrip(float* yuvInOut,
                      const float* sigmaYMap,
                      int32_t w,
                      int32_t bufH,
                      int32_t chromaPasses,
                      float chromaSigma,
                      float lumaStrength,
                      float atrousLumaScale = 0.95f,
                      float shadowChromaSigma = 0.f,
                      float chromaEdgeWeight = 3.0f);

    // Frees transient ping-pong buffers between captures while keeping the VkDevice warm.
    void releaseTransientBuffers();

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool ready_ = false;
};

} // namespace r17isp
