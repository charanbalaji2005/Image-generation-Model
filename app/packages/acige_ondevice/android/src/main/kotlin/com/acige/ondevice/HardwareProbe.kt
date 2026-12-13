package com.acige.ondevice

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtProvider
import android.app.ActivityManager
import android.content.Context
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES20
import android.os.Build
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Probes real mobile hardware capabilities: RAM, CPU (SoC / cores / clock / ISA SIMD),
 * GPU (Vulkan compute + OpenGL ES renderer), and NPU (NNAPI hardware accelerators + ORT EPs).
 */
object HardwareProbe {
    private val nativeLoaded: Boolean = runCatching {
        System.loadLibrary("acige_hw")
        true
    }.getOrDefault(false)

    @Volatile
    private var cachedStatic: StaticHardware? = null

    @JvmStatic
    private external fun nativeProbe(): String

    data class StaticHardware(
        val cpuSoc: String,
        val cpuHardware: String,
        val cpuCores: Int,
        val bigCores: Int,
        val cpuMaxMhz: Int,
        val cpuFeatures: List<String>,
        val abi: String,
        val supportedAbis: List<String>,
        val vulkanSupported: Boolean,
        val vulkanVersion: String,
        val gpuName: String,
        val gpuVendor: String,
        val gpuType: String,
        val gpuDeviceLocalMb: Long,
        val gpuComputeQueues: Int,
        val glesVendor: String,
        val glesRenderer: String,
        val glesVersion: String,
        val npuAvailable: Boolean,
        val npuDevices: List<String>,
        val nnapiAvailable: Boolean,
        val nnapiDevices: List<Map<String, Any>>,
        val availableProviders: List<String>,
        val nnapiProviderUsable: Boolean,
    )

    fun probe(context: Context): Map<String, Any?> {
        val st = staticHardware(context.applicationContext)
        val mem = ActivityManager.MemoryInfo()
        (context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(mem)
        val totalMb = mem.totalMem / (1 shl 20)
        val availMb = mem.availMem / (1 shl 20)

        return mapOf(
            "device" to "${Build.MANUFACTURER} ${Build.MODEL}".trim(),
            "ram_total_mb" to totalMb,
            "ram_available_mb" to availMb,
            "ram_threshold_mb" to mem.threshold / (1 shl 20),
            "ram_sufficient" to (totalMb >= 5500),
            "low_memory" to mem.lowMemory,
            "abi" to st.abi,
            "supported_abis" to st.supportedAbis,
            "cpu_soc" to st.cpuSoc,
            "cpu_hardware" to st.cpuHardware,
            "cpu_cores" to st.cpuCores,
            "threads" to st.bigCores,
            "cpu_max_mhz" to st.cpuMaxMhz,
            "cpu_features" to st.cpuFeatures,
            "gpu_name" to st.gpuName,
            "gpu_vendor" to st.gpuVendor,
            "gpu_type" to st.gpuType,
            "gpu_vram_mb" to st.gpuDeviceLocalMb,
            "gpu_compute" to (st.vulkanSupported && st.gpuComputeQueues > 0),
            "vulkan_supported" to st.vulkanSupported,
            "vulkan_version" to st.vulkanVersion,
            "gles_vendor" to st.glesVendor,
            "gles_renderer" to st.glesRenderer,
            "gles_version" to st.glesVersion,
            "npu_available" to st.npuAvailable,
            "npu_devices" to st.npuDevices,
            "nnapi_available" to st.nnapiAvailable,
            "nnapi_provider_usable" to st.nnapiProviderUsable,
            "nnapi_devices" to st.nnapiDevices,
            "available_providers" to st.availableProviders,
        )
    }

    fun staticHardware(context: Context): StaticHardware {
        cachedStatic?.let { return it }
        synchronized(this) {
            cachedStatic?.let { return it }

            val rawJson = if (nativeLoaded) runCatching { nativeProbe() }.getOrNull() else null
            val root = rawJson?.let { runCatching { JSONObject(it) }.getOrNull() }
            val cpuJson = root?.optJSONObject("cpu")
            val vkJson = root?.optJSONObject("vulkan")
            val nnJson = root?.optJSONObject("nnapi")

            val cpuCores = Runtime.getRuntime().availableProcessors()
            val (bigCores, maxMhz) = cpuTopology(cpuCores)
            val cpuFeatures = jsonStrings(cpuJson?.optJSONArray("features"))
            val cpuHardware = cpuJson?.optString("hardware").orEmpty().ifEmpty { Build.HARDWARE }
            val cpuSoc = resolveSocModel(cpuHardware)

            val (glesVendor, glesRenderer, glesVersion) = probeGles()

            val vkSupported = vkJson?.optBoolean("supported") == true
            val vkVersion = vkJson?.optString("api_version").orEmpty()
            val vkName = vkJson?.optString("gpu_name").orEmpty()
            val vkType = vkJson?.optString("device_type").orEmpty()
            val vkVendorId = vkJson?.optLong("vendor_id") ?: 0L
            val vkMemMb = vkJson?.optLong("device_local_mb") ?: 0L
            val vkComputeQueues = vkJson?.optInt("compute_queues") ?: 0

            val nnDevices = parseNnapiDevices(nnJson?.optJSONArray("devices"))
            val npuDevices = nnDevices.filter { it["type"] == "npu" }.mapNotNull { it["name"] as? String }
            val nnapiHwAccel = nnDevices.any { it["type"] == "npu" || it["type"] == "gpu" }
            val nnapiGpuName = nnDevices.firstOrNull { it["type"] == "gpu" }?.get("name") as? String ?: ""

            val gpuName = listOf(vkName, glesRenderer, nnapiGpuName).firstOrNull { it.isNotBlank() } ?: "Unknown GPU"
            val gpuVendor = resolveGpuVendor(vkVendorId, glesVendor)
            val gpuType = if (vkType.isNotBlank()) vkType else if (glesRenderer.isNotBlank()) "gles" else ""

            val providers = runCatching {
                OrtEnvironment.getAvailableProviders().map { it.name }.sorted()
            }.getOrElse { listOf("CPU") }

            val nnNativeAvail = nnJson?.optBoolean("available") == true || Build.VERSION.SDK_INT >= 27
            val nnProviderUsable = providers.contains(OrtProvider.NNAPI.name) && nnapiHwAccel

            return StaticHardware(
                cpuSoc = cpuSoc,
                cpuHardware = cpuHardware,
                cpuCores = cpuCores,
                bigCores = bigCores,
                cpuMaxMhz = maxMhz,
                cpuFeatures = cpuFeatures,
                abi = Build.SUPPORTED_ABIS.firstOrNull().orEmpty(),
                supportedAbis = Build.SUPPORTED_ABIS.toList(),
                vulkanSupported = vkSupported,
                vulkanVersion = vkVersion,
                gpuName = gpuName,
                gpuVendor = gpuVendor,
                gpuType = gpuType,
                gpuDeviceLocalMb = vkMemMb,
                gpuComputeQueues = vkComputeQueues,
                glesVendor = glesVendor,
                glesRenderer = glesRenderer,
                glesVersion = glesVersion,
                npuAvailable = npuDevices.isNotEmpty(),
                npuDevices = npuDevices,
                nnapiAvailable = nnNativeAvail,
                nnapiDevices = nnDevices,
                availableProviders = providers,
                nnapiProviderUsable = nnProviderUsable,
            ).also { cachedStatic = it }
        }
    }

    private fun resolveSocModel(cpuHardware: String): String {
        val candidates = ArrayList<String>()
        if (Build.VERSION.SDK_INT >= 31) {
            val mfg = Build.SOC_MANUFACTURER.takeIf { it != Build.UNKNOWN && it.isNotBlank() }
            val model = Build.SOC_MODEL.takeIf { it != Build.UNKNOWN && it.isNotBlank() }
            if (model != null) {
                candidates += if (mfg != null && !model.contains(mfg, ignoreCase = true)) "$mfg $model" else model
            }
        }
        systemProperty("ro.soc.model")?.let { candidates += it }
        if (cpuHardware.isNotBlank() && cpuHardware != Build.UNKNOWN) candidates += cpuHardware
        systemProperty("ro.board.platform")?.let { candidates += it }
        if (Build.HARDWARE.isNotBlank() && Build.HARDWARE != Build.UNKNOWN) candidates += Build.HARDWARE
        return candidates.firstOrNull { it.isNotBlank() } ?: "ARM64 Processor"
    }

    private fun systemProperty(key: String): String? = runCatching {
        val cls = Class.forName("android.os.SystemProperties")
        val get = cls.getMethod("get", String::class.java, String::class.java)
        (get.invoke(null, key, "") as? String)?.trim()?.takeIf { it.isNotEmpty() }
    }.getOrNull()

    private fun resolveGpuVendor(vkVendorId: Long, glesVendor: String): String {
        if (glesVendor.isNotBlank()) return glesVendor
        return when (vkVendorId) {
            0x5143L -> "Qualcomm"
            0x13B5L -> "ARM"
            0x1010L -> "Imagination"
            0x1002L -> "AMD"
            0x10DEL -> "NVIDIA"
            0x8086L -> "Intel"
            0x1AE0L -> "Google"
            else -> if (vkVendorId != 0L) "0x${vkVendorId.toString(16)}" else ""
        }
    }

    private fun jsonStrings(arr: JSONArray?): List<String> {
        if (arr == null) return emptyList()
        return (0 until arr.length()).mapNotNull { arr.optString(it).takeIf { s -> s.isNotBlank() } }
    }

    private fun parseNnapiDevices(arr: JSONArray?): List<Map<String, Any>> {
        if (arr == null) return emptyList()
        return (0 until arr.length()).mapNotNull { idx ->
            val o = arr.optJSONObject(idx) ?: return@mapNotNull null
            mapOf(
                "name" to o.optString("name"),
                "type" to o.optString("type"),
                "version" to o.optString("version"),
                "feature_level" to o.optLong("feature_level"),
            )
        }
    }

    /** Returns (performance core count, max clock MHz) across CPU cores. */
    fun cpuTopology(n: Int = Runtime.getRuntime().availableProcessors()): Pair<Int, Int> {
        val freqsKhz = (0 until n).mapNotNull {
            runCatching {
                File("/sys/devices/system/cpu/cpu$it/cpufreq/cpuinfo_max_freq").readText().trim().toLong()
            }.getOrNull()
        }
        if (freqsKhz.size != n || freqsKhz.isEmpty()) {
            val peak = ((freqsKhz.maxOrNull() ?: 0L) / 1000L).toInt()
            return n.coerceIn(1, 4) to peak
        }
        val top = freqsKhz.max()
        val big = freqsKhz.count { it >= top * 0.7 }.coerceIn(2, 6).coerceAtMost(n)
        return big to (top / 1000L).toInt()
    }

    /** Queries GL_VENDOR, GL_RENDERER, GL_VERSION using an offscreen 1x1 EGL pbuffer. */
    private fun probeGles(): Triple<String, String, String> {
        var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
        var context: EGLContext = EGL14.EGL_NO_CONTEXT
        var surface: EGLSurface = EGL14.EGL_NO_SURFACE
        val prevDisplay = EGL14.eglGetCurrentDisplay()
        val prevDraw = EGL14.eglGetCurrentSurface(EGL14.EGL_DRAW)
        val prevRead = EGL14.eglGetCurrentSurface(EGL14.EGL_READ)
        val prevCtx = EGL14.eglGetCurrentContext()
        return try {
            display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            if (display == EGL14.EGL_NO_DISPLAY) return Triple("", "", "")
            val vers = IntArray(2)
            if (!EGL14.eglInitialize(display, vers, 0, vers, 1)) return Triple("", "", "")
            val cfgAttrs = intArrayOf(
                EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT,
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_NONE,
            )
            val configs = arrayOfNulls<EGLConfig>(1)
            val num = IntArray(1)
            if (!EGL14.eglChooseConfig(display, cfgAttrs, 0, configs, 0, 1, num, 0) || num[0] == 0) {
                return Triple("", "", "")
            }
            val config = configs[0] ?: return Triple("", "", "")
            surface = EGL14.eglCreatePbufferSurface(
                display,
                config,
                intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE),
                0,
            )
            context = EGL14.eglCreateContext(
                display,
                config,
                EGL14.EGL_NO_CONTEXT,
                intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE),
                0,
            )
            if (surface == EGL14.EGL_NO_SURFACE || context == EGL14.EGL_NO_CONTEXT) {
                return Triple("", "", "")
            }
            if (!EGL14.eglMakeCurrent(display, surface, surface, context)) return Triple("", "", "")
            val vendor = GLES20.glGetString(GLES20.GL_VENDOR).orEmpty().trim()
            val renderer = GLES20.glGetString(GLES20.GL_RENDERER).orEmpty().trim()
            val version = GLES20.glGetString(GLES20.GL_VERSION).orEmpty().trim()
            Triple(vendor, renderer, version)
        } catch (_: Throwable) {
            Triple("", "", "")
        } finally {
            runCatching {
                if (prevCtx != EGL14.EGL_NO_CONTEXT && prevDisplay != EGL14.EGL_NO_DISPLAY) {
                    EGL14.eglMakeCurrent(prevDisplay, prevDraw, prevRead, prevCtx)
                } else if (display != EGL14.EGL_NO_DISPLAY) {
                    EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
                }
                if (surface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, surface)
                if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context)
            }
        }
    }
}
