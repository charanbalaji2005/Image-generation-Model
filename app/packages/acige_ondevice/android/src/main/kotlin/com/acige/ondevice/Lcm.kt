package com.acige.ondevice

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * SplitMix64 + Box-Muller Gaussian noise. Bit-for-bit the same sequence as `SeededNoise` in
 * server/scripts/build_mobile_pack.py, so a seed gives the same picture on the PC and the phone.
 */
class SeededNoise(seed: Long) {
    private var state = seed

    private fun next(): Long {
        state += GOLDEN
        var z = state
        z = (z xor (z ushr 30)) * MIX1
        z = (z xor (z ushr 27)) * MIX2
        return z xor (z ushr 31)
    }

    private fun uniform(): Double = (next() ushr 11).toDouble() * INV_2_53

    fun normal(n: Int): FloatArray {
        val out = FloatArray(n)
        var i = 0
        while (i < n) {
            val u1 = 1.0 - uniform()
            val u2 = uniform()
            val r = sqrt(-2.0 * ln(u1))
            out[i] = (r * cos(2.0 * PI * u2)).toFloat()
            if (i + 1 < n) out[i + 1] = (r * sin(2.0 * PI * u2)).toFloat()
            i += 2
        }
        return out
    }

    private companion object {
        val GOLDEN = 0x9E3779B97F4A7C15uL.toLong()
        val MIX1 = 0xBF58476D1CE4E5B9uL.toLong()
        val MIX2 = 0x94D049BB133111EBuL.toLong()
        const val INV_2_53 = 1.0 / (1L shl 53)
    }
}

/** Latent Consistency Model scheduler (diffusers LCMScheduler, SD 1.5 betas, epsilon prediction). */
object Lcm {
    private const val TRAIN_STEPS = 1000
    private const val ORIGINAL_STEPS = 50

    val alphasCumprod: DoubleArray = run {
        val start = sqrt(0.00085)
        val end = sqrt(0.012)
        val out = DoubleArray(TRAIN_STEPS)
        var prod = 1.0
        for (i in 0 until TRAIN_STEPS) {
            val b = start + (end - start) * i / (TRAIN_STEPS - 1)
            prod *= 1.0 - b * b
            out[i] = prod
        }
        out
    }

    /** Timesteps for [steps] LCM steps; [strength] < 1 starts part-way (image-to-image). */
    fun timesteps(steps: Int, strength: Double = 1.0): IntArray {
        val k = TRAIN_STEPS / ORIGINAL_STEPS
        val count = maxOf(1, (ORIGINAL_STEPS * strength).toInt())
        val origin = IntArray(count) { (count - it) * k - 1 } // descending
        val n = steps.coerceIn(1, count)
        return IntArray(n) { origin[floor(it.toDouble() * count / n).toInt()] }
    }

    /** One LCM step. Returns (denoised x0 estimate, next sample). [noise] is null on the last step. */
    fun step(sample: FloatArray, eps: FloatArray, t: Int, prevT: Int, noise: FloatArray?): Pair<FloatArray, FloatArray> {
        val aT = alphasCumprod[t]
        val aPrev = if (prevT >= 0) alphasCumprod[prevT] else alphasCumprod[0]
        val scaled = t * 10.0
        val cSkip = (0.25 / (scaled * scaled + 0.25)).toFloat()
        val cOut = (scaled / sqrt(scaled * scaled + 0.25)).toFloat()
        val sqrtA = sqrt(aT).toFloat()
        val sqrtB = sqrt(1 - aT).toFloat()
        val denoised = FloatArray(sample.size)
        for (i in sample.indices) {
            val x0 = (sample[i] - sqrtB * eps[i]) / sqrtA
            denoised[i] = cOut * x0 + cSkip * sample[i]
        }
        if (noise == null) return denoised to denoised
        val sa = sqrt(aPrev).toFloat()
        val sb = sqrt(1 - aPrev).toFloat()
        val next = FloatArray(sample.size) { sa * denoised[it] + sb * noise[it] }
        return denoised to next
    }

    /** Forward-diffuses clean latents to timestep [t] (image-to-image start). */
    fun addNoise(x0: FloatArray, noise: FloatArray, t: Int): FloatArray {
        val a = sqrt(alphasCumprod[t]).toFloat()
        val b = sqrt(1 - alphasCumprod[t]).toFloat()
        return FloatArray(x0.size) { a * x0[it] + b * noise[it] }
    }
}
