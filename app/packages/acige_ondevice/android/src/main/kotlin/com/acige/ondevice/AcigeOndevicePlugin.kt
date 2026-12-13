package com.acige.ondevice

import android.os.Handler
import android.os.Looper
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Method channel `acige_ondevice`: status, load, generate, cancel, unload.
 * Event channel `acige_ondevice/progress`: stage / step events while a generation runs
 * (the same shapes the ACIGE server sends, so the app's progress UI is shared).
 */
class AcigeOndevicePlugin : FlutterPlugin, MethodChannel.MethodCallHandler, EventChannel.StreamHandler {
    private lateinit var channel: MethodChannel
    private lateinit var events: EventChannel
    private var engine: Engine? = null
    private var sink: EventChannel.EventSink? = null
    private val main = Handler(Looper.getMainLooper())
    private lateinit var worker: ExecutorService // model work: one job at a time
    private lateinit var light: ExecutorService  // status queries while a job runs

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        engine = Engine(binding.applicationContext)
        worker = Executors.newSingleThreadExecutor { Thread(it, "acige-ondevice") }
        light = Executors.newSingleThreadExecutor { Thread(it, "acige-ondevice-status") }
        channel = MethodChannel(binding.binaryMessenger, "acige_ondevice")
        channel.setMethodCallHandler(this)
        events = EventChannel(binding.binaryMessenger, "acige_ondevice/progress")
        events.setStreamHandler(this)
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        channel.setMethodCallHandler(null)
        events.setStreamHandler(null)
        engine?.cancel()
        val e = engine
        worker.execute { e?.unload() }
        worker.shutdown()
        light.shutdown()
        engine = null
    }

    override fun onListen(arguments: Any?, events: EventChannel.EventSink?) {
        sink = events
    }

    override fun onCancel(arguments: Any?) {
        sink = null
    }

    private fun emit(ev: Map<String, Any?>) {
        main.post { sink?.success(ev) }
    }

    override fun onMethodCall(call: MethodCall, result: MethodChannel.Result) {
        val e = engine ?: return result.error("detached", "Engine not attached", null)
        when (call.method) {
            "status" -> {
                val backend = call.argument<String>("backend") ?: "auto"
                light.execute { reply(result) { e.status(backend) } }
            }
            "load" -> {
                val withEncoder = call.argument<Boolean>("encoder") == true
                val backend = call.argument<String>("backend") ?: "auto"
                worker.execute { reply(result) { e.load(withEncoder, backend); e.status(backend) } }
            }
            "generate" -> {
                val args = call.arguments as Map<*, *>
                worker.execute { reply(result) { e.generate(args, ::emit) } }
            }
            "cancel" -> {
                e.cancel()
                result.success(null)
            }
            "unload" -> worker.execute { reply(result) { e.unload(); null } }
            else -> result.notImplemented()
        }
    }

    private fun reply(result: MethodChannel.Result, block: () -> Any?) {
        try {
            val value = block()
            main.post { result.success(value) }
        } catch (_: CancelledException) {
            main.post { result.error("cancelled", "Cancelled", null) }
        } catch (oom: OutOfMemoryError) {
            engine?.unload()
            main.post { result.error("out_of_memory", "The phone ran out of memory. Close other apps and try a smaller size.", null) }
        } catch (t: Throwable) {
            main.post { result.error("failed", t.message ?: t.javaClass.simpleName, null) }
        }
    }
}
