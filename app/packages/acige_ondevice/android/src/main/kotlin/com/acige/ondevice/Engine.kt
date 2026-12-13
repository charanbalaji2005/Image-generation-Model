package com.acige.ondevice

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import ai.onnxruntime.providers.NNAPIFlags
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Rect
import android.os.SystemClock
import android.util.Base64
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileNotFoundException
import java.io.IOException
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.util.EnumSet

class CancelledException : Exception("Cancelled")

/**
 * Runs the mobile SD 1.5 + LCM pack (int8 UNet and text encoder, TAESD) with ONNX Runtime,
 * routing supported subgraphs to NNAPI (NPU/GPU) or CPU (ARM64 NEON / big cores). Not thread-safe:
 * the plugin calls [generate], [load] and [unload] from one worker thread; [cancel] and [status]
 * may be called from any thread.
 */
class Engine(private val context: Context) {
    private val env = OrtEnvironment.getEnvironment()
    private var pack: Pack? = null
    private val sessions = HashMap<String, OrtSession>()
    private val sessionProviders = HashMap<String, String>()
    private val sessionBuffers = HashMap<String, MappedByteBuffer>() // keeps APK-mapped models alive with sessions
    @Volatile private var cancelled = false
    @Volatile private var runOptions: OrtSession.RunOptions? = null
    @Volatile private var lastLoadSeconds: Double? = null
    @Volatile private var loadedBackend: String? = null
    @Volatile private var preferredBackend: String = "auto"
    val threads: Int = bigCoreCount()

    data class Pack(val inAssets: Boolean, val root: String, val manifest: JSONObject) {
        val source get() = if (inAssets) "app" else root
    }

    // ------------------------------------------------------------------ pack discovery
    fun findPack(): Pack? {
        val dirs = listOfNotNull(File(context.filesDir, PACK_DIR), context.getExternalFilesDir(null)?.let { File(it, PACK_DIR) })
        for (dir in dirs) {
            val manifest = File(dir, "manifest.json")
            if (manifest.isFile && REQUIRED.all { File(dir, it).isFile }) {
                return Pack(false, dir.absolutePath, JSONObject(manifest.readText()))
            }
        }
        return try {
            val text = context.assets.open("$PACK_DIR/manifest.json").bufferedReader().use { it.readText() }
            Pack(true, PACK_DIR, JSONObject(text))
        } catch (_: IOException) {
            null
        }
    }

    fun status(requestedBackend: String = preferredBackend): Map<String, Any?> {
        val p = pack ?: findPack()
        val norm = normalizeBackend(requestedBackend)
        val hw = HardwareProbe.probe(context)
        val staticHw = HardwareProbe.staticHardware(context)
        val files = p?.manifest?.optJSONObject("files")
        var size = 0L
        files?.keys()?.forEach { size += files.optLong(it) }
        val activeProviders = sessionProviders.toMap()
        val summary = buildBackendSummary(norm, activeProviders, staticHw)

        return LinkedHashMap<String, Any?>(hw).apply {
            put("installed", p != null)
            put("source", p?.source)
            put("name", p?.manifest?.optString("name"))
            put("version", p?.manifest?.optInt("version"))
            put("size_bytes", size)
            put("loaded", sessions.containsKey("unet"))
            put("load_seconds", lastLoadSeconds)
            put("preferred_backend", norm)
            put("loaded_backend", loadedBackend)
            put("providers_active", activeProviders)
            put("backend_summary", summary)
            put("pack_dir", File(context.getExternalFilesDir(null), PACK_DIR).absolutePath)
        }
    }

    // ------------------------------------------------------------------ sessions
    private fun options(useNnapi: Boolean) = OrtSession.SessionOptions().apply {
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL)
        setIntraOpNumThreads(threads)
        setInterOpNumThreads(1)
        setMemoryPatternOptimization(true)
        runCatching { addConfigEntry("session.set_denormal_as_zero", "1") }
        if (useNnapi) {
            addNnapi(EnumSet.of(NNAPIFlags.USE_FP16))
        }
    }

    private fun createSessionFromPack(p: Pack, key: String, file: String, opts: OrtSession.SessionOptions): OrtSession {
        if (!p.inAssets) return env.createSession(File(p.root, file).absolutePath, opts)
        val cachedBuf = sessionBuffers[key]
        if (cachedBuf != null) return env.createSession(cachedBuf, opts)
        val asset = "${p.root}/$file"
        return try {
            // Stored (uncompressed) in the APK: map it straight from the APK file, no copy on disk.
            context.assets.openFd(asset).use { afd ->
                FileInputStream(afd.fileDescriptor).channel.use { ch ->
                    val buf = ch.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                    sessionBuffers[key] = buf
                    env.createSession(buf, opts)
                }
            }
        } catch (_: FileNotFoundException) {
            // Compressed in the APK: extract once to app storage.
            val out = File(context.noBackupFilesDir, "acige_extracted/$file")
            if (!out.isFile) {
                out.parentFile?.mkdirs()
                val tmp = File(out.path + ".part")
                context.assets.open(asset).use { input -> tmp.outputStream().use { input.copyTo(it, 1 shl 20) } }
                tmp.renameTo(out)
            }
            env.createSession(out.absolutePath, opts)
        }
    }

    private fun open(p: Pack, key: String, file: String, wantNnapi: Boolean): Pair<OrtSession, String> {
        if (wantNnapi) {
            try {
                val sess = options(useNnapi = true).use { createSessionFromPack(p, key, file, it) }
                return sess to "NNAPI"
            } catch (_: Throwable) {
                // NNAPI does not support every quantized/dynamic op on all SoCs; fall back cleanly to CPU.
            }
        }
        val sess = options(useNnapi = false).use { createSessionFromPack(p, key, file, it) }
        return sess to "CPU"
    }

    private fun shouldUseNnapi(key: String, backend: String, hw: HardwareProbe.StaticHardware): Boolean {
        if (!hw.nnapiProviderUsable) return false
        return when (backend) {
            "nnapi" -> true
            "auto" -> key == "decoder" || key == "encoder"
            else -> false
        }
    }

    private fun session(name: String): OrtSession =
        sessions[name] ?: throw IllegalStateException("$name is not loaded")

    /** Loads the sessions needed (text encoder, UNet, decoder, and the encoder if [withEncoder]). */
    fun load(withEncoder: Boolean, backend: String = preferredBackend, emit: ((Map<String, Any?>) -> Unit)? = null) {
        val norm = normalizeBackend(backend)
        preferredBackend = norm
        if (loadedBackend != null && loadedBackend != norm && sessions.isNotEmpty()) {
            unload()
        }
        val p = pack ?: findPack() ?: throw IllegalStateException(
            "The on-device model is not installed. Install the APK that includes it, or copy the model " +
                "pack to ${File(context.getExternalFilesDir(null), PACK_DIR).absolutePath}")
        pack = p
        val hw = HardwareProbe.staticHardware(context)
        val wanted = buildList {
            add(Triple("text_encoder", "text_encoder.onnx", shouldUseNnapi("text_encoder", norm, hw)))
            add(Triple("unet", "unet.onnx", shouldUseNnapi("unet", norm, hw)))
            add(Triple("decoder", "taesd_decoder.onnx", shouldUseNnapi("decoder", norm, hw)))
            if (withEncoder) add(Triple("encoder", "taesd_encoder.onnx", shouldUseNnapi("encoder", norm, hw)))
        }.filter { !sessions.containsKey(it.first) }
        if (wanted.isEmpty()) return
        val t0 = SystemClock.elapsedRealtime()
        for ((i, w) in wanted.withIndex()) {
            checkCancelled()
            val (key, file, wantNnapi) = w
            val targetLabel = if (wantNnapi) "NPU/GPU (NNAPI)" else "CPU"
            emit?.invoke(stage("loading_model", "Loading $file for $targetLabel (${i + 1}/${wanted.size})"))
            val (sess, provider) = open(p, key, file, wantNnapi)
            sessions[key] = sess
            sessionProviders[key] = provider
        }
        loadedBackend = norm
        if (wanted.any { it.first == "unet" }) lastLoadSeconds = (SystemClock.elapsedRealtime() - t0) / 1000.0
    }

    fun unload() {
        sessions.values.forEach { runCatching { it.close() } }
        sessions.clear()
        sessionProviders.clear()
        sessionBuffers.clear()
        pack = null
        loadedBackend = null
    }

    fun cancel() {
        cancelled = true
        runCatching { runOptions?.setTerminate(true) }
    }

    private fun checkCancelled() {
        if (cancelled) throw CancelledException()
    }

    // ------------------------------------------------------------------ generation
    fun generate(req: Map<*, *>, emit: (Map<String, Any?>) -> Unit): Map<String, Any?> {
        cancelled = false
        val tokens = (req["tokens"] as List<*>).map { (it as Number).toLong() }.toLongArray()
        require(tokens.size == 77) { "Expected 77 prompt tokens, got ${tokens.size}" }
        val width = snap((req["width"] as Number?)?.toInt() ?: 512)
        val height = snap((req["height"] as Number?)?.toInt() ?: 512)
        val seed = (req["seed"] as Number?)?.toLong() ?: System.nanoTime()
        val steps = ((req["steps"] as Number?)?.toInt() ?: 4).coerceIn(1, 12)
        val initImage = req["init_image"] as ByteArray?
        val strength = ((req["strength"] as Number?)?.toDouble() ?: 0.6).coerceIn(0.05, 1.0)
        val wantPreview = req["preview"] as Boolean? ?: true
        val backend = normalizeBackend(req["backend"] as String? ?: preferredBackend)

        val tStart = SystemClock.elapsedRealtime()
        val ro = OrtSession.RunOptions()
        runOptions = ro
        try {
            load(withEncoder = initImage != null, backend = backend, emit = emit)
            val tLoaded = SystemClock.elapsedRealtime()
            val hw = HardwareProbe.staticHardware(context)
            val unetEp = sessionProviders["unet"] ?: "CPU"
            val decEp = sessionProviders["decoder"] ?: "CPU"

            emit(stage("encoding_prompt", "Encoding the prompt with CLIP"))
            val cond = longTensor(tokens, longArrayOf(1, 77)).use { run1("text_encoder", ro, mapOf("input_ids" to it)) }
            val condTensor = floatTensor(cond, longArrayOf(1, 77, 768))
            val tText = SystemClock.elapsedRealtime()

            val h = height / 8
            val w = width / 8
            val n = 4 * h * w
            val shape = longArrayOf(1, 4, h.toLong(), w.toLong())
            val noise = SeededNoise(seed)
            val ts: IntArray
            var latents: FloatArray
            if (initImage != null) {
                emit(stage("encoding_prompt", "Encoding the reference image"))
                val rgb = imageToChw(initImage, width, height)
                val x0 = floatTensor(rgb, longArrayOf(1, 3, height.toLong(), width.toLong())).use {
                    run1("encoder", ro, mapOf("image" to it))
                }
                ts = Lcm.timesteps(steps, strength)
                latents = Lcm.addNoise(x0, noise.normal(n), ts[0])
            } else {
                ts = Lcm.timesteps(steps)
                latents = noise.normal(n)
            }

            emit(stage("denoising", "${ts.size} LCM steps via $unetEp ($threads threads · ${hw.cpuSoc})"))
            val tLoop = SystemClock.elapsedRealtime()
            try {
                for ((i, t) in ts.withIndex()) {
                    checkCancelled()
                    val eps = floatTensor(latents, shape).use { s ->
                        floatTensor(floatArrayOf(t.toFloat()), longArrayOf(1)).use { tt ->
                            run1("unet", ro, mapOf("sample" to s, "timestep" to tt, "encoder_hidden_states" to condTensor))
                        }
                    }
                    val last = i == ts.size - 1
                    val (denoised, next) = Lcm.step(latents, eps, t, if (last) -1 else ts[i + 1], if (last) null else noise.normal(n))
                    latents = next
                    val done = i + 1
                    val perStep = (SystemClock.elapsedRealtime() - tLoop) / 1000.0 / done
                    emit(buildMap {
                        put("type", "step")
                        put("step", done)
                        put("total", ts.size)
                        put("stage_eta_s", perStep * (ts.size - done))
                        if (wantPreview && !last) put("preview", previewPng(denoised, h, w))
                    })
                }
            } finally {
                condTensor.close()
            }
            val tUnet = SystemClock.elapsedRealtime()

            checkCancelled()
            emit(stage("decoding", "Decoding with TAESD via $decEp"))
            val rgb = floatTensor(latents, shape).use { run1("decoder", ro, mapOf("latents" to it)) }
            val tDecode = SystemClock.elapsedRealtime()
            emit(stage("saving", "Encoding PNG"))
            val png = chwToPng(rgb, width, height)
            val tEnd = SystemClock.elapsedRealtime()
            val summary = buildBackendSummary(backend, sessionProviders, hw)
            return mapOf(
                "png" to png,
                "width" to width,
                "height" to height,
                "seed" to seed,
                "steps" to ts.size,
                "strength" to if (initImage != null) strength else null,
                "threads" to threads,
                "backend" to backend,
                "backend_summary" to summary,
                "providers_active" to sessionProviders.toMap(),
                "cpu_soc" to hw.cpuSoc,
                "gpu_name" to hw.gpuName,
                "npu_available" to hw.npuAvailable,
                "timings" to mapOf(
                    "load_s" to (tLoaded - tStart) / 1000.0,
                    "text_s" to (tText - tLoaded) / 1000.0,
                    "unet_s" to (tUnet - tLoop) / 1000.0,
                    "decode_s" to (tDecode - tUnet) / 1000.0,
                    "total_s" to (tEnd - tStart) / 1000.0,
                ),
            )
        } catch (e: OrtException) {
            if (cancelled) throw CancelledException()
            throw e
        } finally {
            runOptions = null
            ro.close()
        }
    }

    private fun run1(name: String, ro: OrtSession.RunOptions, inputs: Map<String, OnnxTensor>): FloatArray {
        try {
            session(name).run(inputs, ro).use { res ->
                val buf = (res[0] as OnnxTensor).floatBuffer
                val out = FloatArray(buf.remaining())
                buf.get(out)
                return out
            }
        } catch (e: OrtException) {
            // If NNAPI rejects a dynamic tensor shape at runtime, transparently fall back to CPU once.
            val p = pack
            if (!cancelled && p != null && sessionProviders[name] == "NNAPI") {
                val file = SESSION_FILES[name]
                if (file != null) {
                    runCatching { sessions[name]?.close() }
                    val (fallback, actual) = open(p, name, file, wantNnapi = false)
                    sessions[name] = fallback
                    sessionProviders[name] = actual
                    fallback.run(inputs, ro).use { res ->
                        val buf = (res[0] as OnnxTensor).floatBuffer
                        val out = FloatArray(buf.remaining())
                        buf.get(out)
                        return out
                    }
                }
            }
            throw e
        }
    }

    private fun floatTensor(data: FloatArray, shape: LongArray) = OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape)
    private fun longTensor(data: LongArray, shape: LongArray) = OnnxTensor.createTensor(env, LongBuffer.wrap(data), shape)

    private fun stage(stage: String, message: String) =
        mapOf<String, Any?>("type" to "stage", "stage" to stage, "message" to message, "model" to MODEL_KEY)

    // ------------------------------------------------------------------ images
    /** Cheap preview: SD 1.5 latents -> RGB with a fixed linear map, at latent resolution. */
    private fun previewPng(lat: FloatArray, h: Int, w: Int): String {
        val px = IntArray(h * w)
        val plane = h * w
        for (i in 0 until plane) {
            val l0 = lat[i]
            val l1 = lat[plane + i]
            val l2 = lat[2 * plane + i]
            val l3 = lat[3 * plane + i]
            val r = 0.298f * l0 + 0.187f * l1 - 0.158f * l2 - 0.184f * l3
            val g = 0.207f * l0 + 0.286f * l1 + 0.189f * l2 - 0.271f * l3
            val b = 0.208f * l0 + 0.173f * l1 + 0.264f * l2 - 0.473f * l3
            px[i] = (0xFF shl 24) or (to8((r + 1) / 2) shl 16) or (to8((g + 1) / 2) shl 8) or to8((b + 1) / 2)
        }
        val bmp = Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)
        val out = ByteArrayOutputStream()
        bmp.compress(Bitmap.CompressFormat.PNG, 100, out)
        bmp.recycle()
        return Base64.encodeToString(out.toByteArray(), Base64.NO_WRAP)
    }

    private fun chwToPng(chw: FloatArray, width: Int, height: Int): ByteArray {
        val plane = width * height
        val px = IntArray(plane) {
            (0xFF shl 24) or (to8(chw[it]) shl 16) or (to8(chw[plane + it]) shl 8) or to8(chw[2 * plane + it])
        }
        val bmp = Bitmap.createBitmap(px, width, height, Bitmap.Config.ARGB_8888)
        val out = ByteArrayOutputStream()
        bmp.compress(Bitmap.CompressFormat.PNG, 100, out)
        bmp.recycle()
        return out.toByteArray()
    }

    /** Decodes an image, centre-crops it to the target aspect, resizes, returns CHW floats in [0,1]. */
    private fun imageToChw(bytes: ByteArray, width: Int, height: Int): FloatArray {
        val src = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
            ?: throw IllegalArgumentException("The reference image could not be decoded")
        val target = width.toDouble() / height
        var cw = src.width
        var ch = src.height
        if (cw.toDouble() / ch > target) cw = (ch * target).toInt() else ch = (cw / target).toInt()
        val left = (src.width - cw) / 2
        val top = (src.height - ch) / 2
        val dst = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        Canvas(dst).drawBitmap(src, Rect(left, top, left + cw, top + ch), Rect(0, 0, width, height), Paint(Paint.FILTER_BITMAP_FLAG))
        src.recycle()
        val px = IntArray(width * height)
        dst.getPixels(px, 0, width, 0, 0, width, height)
        dst.recycle()
        val plane = width * height
        val out = FloatArray(3 * plane)
        for (i in 0 until plane) {
            val c = px[i]
            out[i] = ((c shr 16) and 0xFF) / 255f
            out[plane + i] = ((c shr 8) and 0xFF) / 255f
            out[2 * plane + i] = (c and 0xFF) / 255f
        }
        return out
    }

    private fun to8(v: Float): Int = (v * 255f + 0.5f).toInt().coerceIn(0, 255)

    companion object {
        const val PACK_DIR = "acige_mobile"
        const val MODEL_KEY = "sd15_mobile"
        val REQUIRED = listOf("text_encoder.onnx", "unet.onnx", "taesd_decoder.onnx", "taesd_encoder.onnx")
        private val SESSION_FILES = mapOf(
            "text_encoder" to "text_encoder.onnx",
            "unet" to "unet.onnx",
            "decoder" to "taesd_decoder.onnx",
            "encoder" to "taesd_encoder.onnx",
        )

        fun normalizeBackend(raw: String?): String = when (raw?.lowercase()) {
            "nnapi", "npu", "gpu" -> "nnapi"
            "cpu" -> "cpu"
            else -> "auto"
        }

        fun buildBackendSummary(
            backend: String,
            active: Map<String, String>,
            hw: HardwareProbe.StaticHardware,
        ): String {
            val isa = hw.cpuFeatures.take(3).joinToString("/")
            val cpuTag = if (isa.isNotBlank()) "CPU ($isa)" else "CPU"
            if (active.isNotEmpty()) {
                val unet = active["unet"] ?: "CPU"
                val dec = active["decoder"] ?: "CPU"
                if (unet == "NNAPI" && dec == "NNAPI") return "NNAPI (NPU/GPU)"
                if (dec == "NNAPI") return "$cpuTag UNet · NNAPI VAE"
                return "$cpuTag (${hw.bigCores} threads)"
            }
            return when {
                backend == "cpu" || !hw.nnapiProviderUsable -> "$cpuTag (${hw.bigCores} threads)"
                backend == "nnapi" -> "NNAPI (NPU/GPU) + $cpuTag fallback"
                else -> "$cpuTag UNet · NNAPI VAE"
            }
        }

        /** Multiples of 64 px (8 latent px, the UNet's downsampling factor), 256-768. */
        fun snap(v: Int): Int = ((v + 32) / 64 * 64).coerceIn(256, 768)

        /** Number of performance cores (ORT runs best on those alone); 4 when unknown. */
        fun bigCoreCount(): Int = HardwareProbe.cpuTopology().first
    }
}
