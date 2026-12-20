package com.cinecaption.app

import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.Build
import java.io.ByteArrayOutputStream
import java.nio.ByteOrder
import kotlin.math.min
import kotlin.math.sqrt

object AudioExtractor {
    const val TARGET_SAMPLE_RATE = 16000

    fun extract16kMonoFloat(
        context: Context,
        uri: Uri,
        isCancelled: () -> Boolean,
        onProgress: (Int) -> Unit,
    ): FloatArray {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        try {
            extractor.setDataSource(context, uri, null)
            var audioTrackIndex = -1
            var format: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val trackFormat = extractor.getTrackFormat(i)
                val mime = trackFormat.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("audio/")) {
                    audioTrackIndex = i
                    format = trackFormat
                    break
                }
            }
            if (audioTrackIndex < 0 || format == null) {
                throw IllegalStateException("This video file does not contain a readable audio track.")
            }

            extractor.selectTrack(audioTrackIndex)
            val mime = format.getString(MediaFormat.KEY_MIME)!!
            var sampleRate = if (format.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            } else {
                44100
            }
            var channels = if (format.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            } else {
                2
            }
            val durationUs = if (format.containsKey(MediaFormat.KEY_DURATION)) {
                format.getLong(MediaFormat.KEY_DURATION).coerceAtLeast(1L)
            } else {
                1L
            }

            codec = MediaCodec.createDecoderByType(mime)
            codec.configure(format, null, null, 0)
            codec.start()

            val bufferInfo = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            val monoAccumulator = FloatAccumulator()
            var lastReportedPct = -1

            while (!outputDone) {
                if (isCancelled()) {
                    throw InterruptedException("Cancelled")
                }

                if (!inputDone) {
                    val inputIndex = codec.dequeueInputBuffer(10_000)
                    if (inputIndex >= 0) {
                        val inputBuffer = codec.getInputBuffer(inputIndex)!!
                        val sampleSize = extractor.readSampleData(inputBuffer, 0)
                        if (sampleSize < 0) {
                            codec.queueInputBuffer(
                                inputIndex,
                                0,
                                0,
                                0L,
                                MediaCodec.BUFFER_FLAG_END_OF_STREAM,
                            )
                            inputDone = true
                        } else {
                            val ptsUs = extractor.sampleTime.coerceAtLeast(0L)
                            codec.queueInputBuffer(inputIndex, 0, sampleSize, ptsUs, 0)
                            extractor.advance()
                            if (durationUs > 1L) {
                                val pct = ((ptsUs * 100L) / durationUs).toInt().coerceIn(0, 99)
                                if (pct != lastReportedPct) {
                                    lastReportedPct = pct
                                    onProgress(pct)
                                }
                            }
                        }
                    }
                }

                val outputIndex = codec.dequeueOutputBuffer(bufferInfo, 10_000)
                when {
                    outputIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        val outFormat = codec.outputFormat
                        if (outFormat.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                            sampleRate = outFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                        }
                        if (outFormat.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                            channels = outFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                        }
                    }

                    outputIndex >= 0 -> {
                        val outBuf = codec.getOutputBuffer(outputIndex)
                        if (outBuf != null && bufferInfo.size > 0) {
                            outBuf.position(bufferInfo.offset)
                            outBuf.limit(bufferInfo.offset + bufferInfo.size)
                            val pcmShorts = outBuf.order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                            val totalShorts = pcmShorts.remaining()
                            val safeChannels = channels.coerceAtLeast(1)
                            val frames = totalShorts / safeChannels
                            if (frames > 0) {
                                val frameArr = ShortArray(totalShorts)
                                pcmShorts.get(frameArr)
                                monoAccumulator.appendDownmixedAndResampled(
                                    frameArr,
                                    safeChannels,
                                    sampleRate,
                                )
                            }
                        }
                        codec.releaseOutputBuffer(outputIndex, false)
                        if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            outputDone = true
                        }
                    }
                }
            }

            onProgress(100)
            val result = monoAccumulator.toFloatArray()
            if (result.isEmpty()) {
                throw IllegalStateException("No audio samples could be decoded from this video.")
            }
            return result
        } finally {
            try {
                codec?.stop()
            } catch (_: Exception) {
            }
            try {
                codec?.release()
            } catch (_: Exception) {
            }
            try {
                extractor.release()
            } catch (_: Exception) {
            }
        }
    }

    /**
     * Collect up to 30 seconds of voiced audio (skipping intro silence/music) for language detection.
     */
    fun extractVoicedSample(audio: FloatArray, maxSeconds: Int = 30): FloatArray {
        val targetLen = min(audio.size, maxSeconds * TARGET_SAMPLE_RATE)
        val window = TARGET_SAMPLE_RATE / 2 // 0.5s windows
        val scanLimit = min(audio.size, 600 * TARGET_SAMPLE_RATE)
        val out = FloatArray(targetLen)
        var written = 0
        var idx = 0
        while (idx + window <= scanLimit && written < targetLen) {
            var sumSq = 0.0
            for (j in idx until idx + window) {
                val v = audio[j].toDouble()
                sumSq += v * v
            }
            val rms = sqrt(sumSq / window)
            if (rms >= 0.01) {
                val copyLen = min(window, targetLen - written)
                System.arraycopy(audio, idx, out, written, copyLen)
                written += copyLen
            }
            idx += window
        }
        return if (written >= TARGET_SAMPLE_RATE) {
            out.copyOf(written)
        } else {
            audio.copyOf(targetLen)
        }
    }

    private class FloatAccumulator {
        private var data = FloatArray(TARGET_SAMPLE_RATE * 30)
        private var size = 0
        private var srcPhase = 0.0

        fun appendDownmixedAndResampled(
            interleaved: ShortArray,
            channels: Int,
            srcSampleRate: Int,
        ) {
            val frames = interleaved.size / channels
            if (frames <= 0) return

            val step = srcSampleRate.toDouble() / TARGET_SAMPLE_RATE.toDouble()
            while (srcPhase < frames) {
                val frameIdx = srcPhase.toInt()
                val nextIdx = (frameIdx + 1).coerceAtMost(frames - 1)
                val frac = (srcPhase - frameIdx).toFloat()

                var sum0 = 0f
                var sum1 = 0f
                val base0 = frameIdx * channels
                val base1 = nextIdx * channels
                for (c in 0 until channels) {
                    sum0 += interleaved[base0 + c] / 32768f
                    sum1 += interleaved[base1 + c] / 32768f
                }
                val s0 = sum0 / channels
                val s1 = sum1 / channels
                val sample = (s0 + (s1 - s0) * frac).coerceIn(-1f, 1f)
                append(sample)
                srcPhase += step
            }
            srcPhase -= frames
        }

        private fun append(value: Float) {
            if (size >= data.size) {
                data = data.copyOf((data.size * 3) / 2 + 1024)
            }
            data[size++] = value
        }

        fun toFloatArray(): FloatArray = data.copyOf(size)
    }
}
