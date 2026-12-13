#include <jni.h>
#include <dlfcn.h>
#include <sys/auxv.h>

#if defined(__aarch64__) || defined(__arm__)
#include <asm/hwcap.h>
#endif

#include <android/NeuralNetworks.h>
#include <vulkan/vulkan.h>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string jsonEscape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

std::string trim(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

struct CpuInfo {
    std::string hardware;
    std::vector<std::string> features;
};

CpuInfo probeCpu() {
    CpuInfo info;
    std::ifstream cpu("/proc/cpuinfo");
    std::string line;
    std::string fallbackModel;
    while (std::getline(cpu, line)) {
        auto pos = line.find(':');
        if (pos == std::string::npos) continue;
        std::string key = trim(line.substr(0, pos));
        std::string val = trim(line.substr(pos + 1));
        if (val.empty()) continue;
        if (key == "Hardware" && info.hardware.empty()) {
            info.hardware = val;
        } else if ((key == "model name" || key == "Processor") && fallbackModel.empty()) {
            fallbackModel = val;
        }
    }
    if (info.hardware.empty()) info.hardware = fallbackModel;

#if defined(__aarch64__)
    unsigned long hwcap = getauxval(AT_HWCAP);
    unsigned long hwcap2 = getauxval(AT_HWCAP2);
    if (hwcap & HWCAP_ASIMD) info.features.emplace_back("NEON");
#ifdef HWCAP_ASIMDHP
    if (hwcap & HWCAP_ASIMDHP) info.features.emplace_back("FP16");
#endif
#ifdef HWCAP_ASIMDDP
    if (hwcap & HWCAP_ASIMDDP) info.features.emplace_back("DotProd");
#endif
#ifdef HWCAP_ASIMDFHM
    if (hwcap & HWCAP_ASIMDFHM) info.features.emplace_back("FHM");
#endif
#ifdef HWCAP2_I8MM
    if (hwcap2 & HWCAP2_I8MM) info.features.emplace_back("I8MM");
#endif
#ifdef HWCAP_SVE
    if (hwcap & HWCAP_SVE) info.features.emplace_back("SVE");
#endif
#ifdef HWCAP2_SVE2
    if (hwcap2 & HWCAP2_SVE2) info.features.emplace_back("SVE2");
#endif
#elif defined(__arm__)
    unsigned long hwcap = getauxval(AT_HWCAP);
#ifdef HWCAP_NEON
    if (hwcap & HWCAP_NEON) info.features.emplace_back("NEON");
#endif
#ifdef HWCAP_VFPV4
    if (hwcap & HWCAP_VFPV4) info.features.emplace_back("VFPv4");
#endif
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) info.features.emplace_back("AVX2");
    else if (__builtin_cpu_supports("avx")) info.features.emplace_back("AVX");
    if (__builtin_cpu_supports("fma")) info.features.emplace_back("FMA");
#endif
    return info;
}

struct VulkanInfo {
    bool supported = false;
    std::string apiVersion;
    std::string gpuName;
    std::string deviceType;
    uint32_t vendorId = 0;
    uint64_t deviceLocalMb = 0;
    uint32_t computeQueues = 0;
};

const char* vkDeviceTypeLabel(VkPhysicalDeviceType t) {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete";
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual";
        case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
        default: return "other";
    }
}

VulkanInfo probeVulkan() {
    VulkanInfo info;
    void* lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return info;

    auto pCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(dlsym(lib, "vkCreateInstance"));
    auto pDestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(dlsym(lib, "vkDestroyInstance"));
    auto pEnumDevices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(dlsym(lib, "vkEnumeratePhysicalDevices"));
    auto pGetProps = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(dlsym(lib, "vkGetPhysicalDeviceProperties"));
    auto pGetMem = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(dlsym(lib, "vkGetPhysicalDeviceMemoryProperties"));
    auto pGetQueues = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(dlsym(lib, "vkGetPhysicalDeviceQueueFamilyProperties"));

    if (!pCreateInstance || !pDestroyInstance || !pEnumDevices || !pGetProps || !pGetMem || !pGetQueues) {
        dlclose(lib);
        return info;
    }

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "ACIGE";
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = VK_API_VERSION_1_0;

    VkInstanceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;

    VkInstance instance = VK_NULL_HANDLE;
    if (pCreateInstance(&createInfo, nullptr, &instance) != VK_SUCCESS || instance == VK_NULL_HANDLE) {
        dlclose(lib);
        return info;
    }

    uint32_t count = 0;
    if (pEnumDevices(instance, &count, nullptr) == VK_SUCCESS && count > 0) {
        std::vector<VkPhysicalDevice> devices(count);
        if (pEnumDevices(instance, &count, devices.data()) == VK_SUCCESS && count > 0) {
            // Prefer discrete/integrated GPU over CPU or virtual fallbacks.
            VkPhysicalDevice chosen = devices[0];
            VkPhysicalDeviceProperties bestProps{};
            pGetProps(chosen, &bestProps);
            for (uint32_t i = 1; i < count; ++i) {
                VkPhysicalDeviceProperties p{};
                pGetProps(devices[i], &p);
                auto rank = [](VkPhysicalDeviceType t) {
                    if (t == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return 3;
                    if (t == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) return 2;
                    if (t == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) return 1;
                    return 0;
                };
                if (rank(p.deviceType) > rank(bestProps.deviceType)) {
                    chosen = devices[i];
                    bestProps = p;
                }
            }

            info.supported = true;
            info.gpuName = bestProps.deviceName;
            info.deviceType = vkDeviceTypeLabel(bestProps.deviceType);
            info.vendorId = bestProps.vendorID;

            uint32_t v = bestProps.apiVersion;
            char vbuf[32];
            std::snprintf(vbuf, sizeof(vbuf), "%u.%u.%u", VK_VERSION_MAJOR(v), VK_VERSION_MINOR(v), VK_VERSION_PATCH(v));
            info.apiVersion = vbuf;

            VkPhysicalDeviceMemoryProperties memProps{};
            pGetMem(chosen, &memProps);
            uint64_t totalBytes = 0;
            for (uint32_t h = 0; h < memProps.memoryHeapCount; ++h) {
                if (memProps.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                    totalBytes += memProps.memoryHeaps[h].size;
                }
            }
            info.deviceLocalMb = totalBytes / (1024ULL * 1024ULL);

            uint32_t qCount = 0;
            pGetQueues(chosen, &qCount, nullptr);
            if (qCount > 0) {
                std::vector<VkQueueFamilyProperties> queues(qCount);
                pGetQueues(chosen, &qCount, queues.data());
                for (const auto& q : queues) {
                    if (q.queueFlags & VK_QUEUE_COMPUTE_BIT) info.computeQueues += q.queueCount;
                }
            }
        }
    }

    pDestroyInstance(instance, nullptr);
    dlclose(lib);
    return info;
}

struct NnapiDeviceInfo {
    std::string name;
    std::string type;
    std::string version;
    int64_t featureLevel = 0;
};

struct NnapiProbeResult {
    bool available = false;
    std::vector<NnapiDeviceInfo> devices;
};

const char* nnapiTypeLabel(int32_t t) {
    switch (t) {
        case ANEURALNETWORKS_DEVICE_ACCELERATOR: return "npu";
        case ANEURALNETWORKS_DEVICE_GPU: return "gpu";
        case ANEURALNETWORKS_DEVICE_CPU: return "cpu";
        case ANEURALNETWORKS_DEVICE_OTHER: return "other";
        default: return "unknown";
    }
}

NnapiProbeResult probeNnapi() {
    NnapiProbeResult res;
    void* lib = dlopen("libneuralnetworks.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return res;

    using FnGetCount = int (*)(uint32_t*);
    using FnGetDev = int (*)(uint32_t, ANeuralNetworksDevice**);
    using FnGetName = int (*)(const ANeuralNetworksDevice*, const char**);
    using FnGetType = int (*)(const ANeuralNetworksDevice*, int32_t*);
    using FnGetVer = int (*)(const ANeuralNetworksDevice*, const char**);
    using FnGetLevel = int (*)(const ANeuralNetworksDevice*, int64_t*);

    auto fnCount = reinterpret_cast<FnGetCount>(dlsym(lib, "ANeuralNetworks_getDeviceCount"));
    auto fnDev = reinterpret_cast<FnGetDev>(dlsym(lib, "ANeuralNetworks_getDevice"));
    auto fnName = reinterpret_cast<FnGetName>(dlsym(lib, "ANeuralNetworksDevice_getName"));
    auto fnType = reinterpret_cast<FnGetType>(dlsym(lib, "ANeuralNetworksDevice_getType"));
    auto fnVer = reinterpret_cast<FnGetVer>(dlsym(lib, "ANeuralNetworksDevice_getVersion"));
    auto fnLevel = reinterpret_cast<FnGetLevel>(dlsym(lib, "ANeuralNetworksDevice_getFeatureLevel"));

    if (!fnCount || !fnDev || !fnName || !fnType) {
        dlclose(lib);
        return res;
    }

    uint32_t count = 0;
    if (fnCount(&count) == ANEURALNETWORKS_NO_ERROR) {
        res.available = true;
        for (uint32_t i = 0; i < count; ++i) {
            ANeuralNetworksDevice* dev = nullptr;
            if (fnDev(i, &dev) != ANEURALNETWORKS_NO_ERROR || !dev) continue;
            NnapiDeviceInfo info;
            const char* name = nullptr;
            if (fnName(dev, &name) == ANEURALNETWORKS_NO_ERROR && name) info.name = name;
            int32_t type = ANEURALNETWORKS_DEVICE_UNKNOWN;
            if (fnType(dev, &type) == ANEURALNETWORKS_NO_ERROR) info.type = nnapiTypeLabel(type);
            const char* ver = nullptr;
            if (fnVer && fnVer(dev, &ver) == ANEURALNETWORKS_NO_ERROR && ver) info.version = ver;
            int64_t lvl = 0;
            if (fnLevel && fnLevel(dev, &lvl) == ANEURALNETWORKS_NO_ERROR) info.featureLevel = lvl;
            res.devices.push_back(info);
        }
    }

    dlclose(lib);
    return res;
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_acige_ondevice_HardwareProbe_nativeProbe(JNIEnv* env, jclass /* clazz */) {
    CpuInfo cpu = probeCpu();
    VulkanInfo vk = probeVulkan();
    NnapiProbeResult nn = probeNnapi();

    std::ostringstream js;
    js << "{";
    js << "\"cpu\":{\"hardware\":\"" << jsonEscape(cpu.hardware) << "\",\"features\":[";
    for (size_t i = 0; i < cpu.features.size(); ++i) {
        if (i > 0) js << ",";
        js << "\"" << jsonEscape(cpu.features[i]) << "\"";
    }
    js << "]},";

    js << "\"vulkan\":{\"supported\":" << (vk.supported ? "true" : "false")
       << ",\"api_version\":\"" << jsonEscape(vk.apiVersion) << "\""
       << ",\"gpu_name\":\"" << jsonEscape(vk.gpuName) << "\""
       << ",\"device_type\":\"" << jsonEscape(vk.deviceType) << "\""
       << ",\"vendor_id\":" << vk.vendorId
       << ",\"device_local_mb\":" << vk.deviceLocalMb
       << ",\"compute_queues\":" << vk.computeQueues << "},";

    js << "\"nnapi\":{\"available\":" << (nn.available ? "true" : "false") << ",\"devices\":[";
    for (size_t i = 0; i < nn.devices.size(); ++i) {
        if (i > 0) js << ",";
        const auto& d = nn.devices[i];
        js << "{\"name\":\"" << jsonEscape(d.name) << "\""
           << ",\"type\":\"" << jsonEscape(d.type) << "\""
           << ",\"version\":\"" << jsonEscape(d.version) << "\""
           << ",\"feature_level\":" << d.featureLevel << "}";
    }
    js << "]}";
    js << "}";

    return env->NewStringUTF(js.str().c_str());
}
