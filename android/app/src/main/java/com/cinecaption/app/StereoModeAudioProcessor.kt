package com.cinecaption.app

import androidx.annotation.OptIn
import androidx.media3.common.C
import androidx.media3.common.audio.AudioProcessor
import androidx.media3.common.audio.BaseAudioProcessor
import androidx.media3.common.util.UnstableApi
import java.nio.ByteBuffer

enum class StereoMode(val label: String) {
    STEREO("Stereo"),
    MONO("Mono"),
    LEFT("Left"),
    RIGHT("Right"),
    REVERSE("Reverse Stereo"),
}

@OptIn(UnstableApi::class)
class StereoModeAudioProcessor : BaseAudioProcessor() {
    @Volatile
    var mode: StereoMode = StereoMode.STEREO

    override fun onConfigure(inputAudioFormat: AudioProcessor.AudioFormat): AudioProcessor.AudioFormat {
        val supportedEncoding =
            inputAudioFormat.encoding == C.ENCODING_PCM_16BIT ||
                inputAudioFormat.encoding == C.ENCODING_PCM_FLOAT
        if (!supportedEncoding || inputAudioFormat.channelCount != 2) {
            return AudioProcessor.AudioFormat.NOT_SET
        }
        return inputAudioFormat
    }

    override fun queueInput(inputBuffer: ByteBuffer) {
        val remaining = inputBuffer.remaining()
        if (remaining == 0) return

        val currentMode = mode
        val out = replaceOutputBuffer(remaining)
        if (currentMode == StereoMode.STEREO) {
            out.put(inputBuffer)
            out.flip()
            return
        }

        if (inputAudioFormat.encoding == C.ENCODING_PCM_FLOAT) {
            val frameBytes = 8
            val alignedLimit = inputBuffer.position() + (remaining / frameBytes) * frameBytes
            while (inputBuffer.position() < alignedLimit) {
                val l = inputBuffer.getFloat()
                val r = inputBuffer.getFloat()
                when (currentMode) {
                    StereoMode.MONO -> {
                        val m = (l + r) * 0.5f
                        out.putFloat(m)
                        out.putFloat(m)
                    }
                    StereoMode.LEFT -> {
                        out.putFloat(l)
                        out.putFloat(l)
                    }
                    StereoMode.RIGHT -> {
                        out.putFloat(r)
                        out.putFloat(r)
                    }
                    StereoMode.REVERSE -> {
                        out.putFloat(r)
                        out.putFloat(l)
                    }
                    StereoMode.STEREO -> {
                        out.putFloat(l)
                        out.putFloat(r)
                    }
                }
            }
            out.flip()
            return
        }

        val frameBytes = 4 // 2 channels * 2 bytes (16-bit PCM)
        val alignedLimit = inputBuffer.position() + (remaining / frameBytes) * frameBytes
        while (inputBuffer.position() < alignedLimit) {
            val l = inputBuffer.getShort()
            val r = inputBuffer.getShort()
            when (currentMode) {
                StereoMode.MONO -> {
                    val m = ((l.toInt() + r.toInt()) / 2).toShort()
                    out.putShort(m)
                    out.putShort(m)
                }
                StereoMode.LEFT -> {
                    out.putShort(l)
                    out.putShort(l)
                }
                StereoMode.RIGHT -> {
                    out.putShort(r)
                    out.putShort(r)
                }
                StereoMode.REVERSE -> {
                    out.putShort(r)
                    out.putShort(l)
                }
                StereoMode.STEREO -> {
                    out.putShort(l)
                    out.putShort(r)
                }
            }
        }
        out.flip()
    }
}
