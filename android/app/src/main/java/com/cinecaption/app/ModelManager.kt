package com.cinecaption.app

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

enum class WhisperModelType(val fileName: String, val label: String, val url: String) {
    BASE(
        fileName = "ggml-base.bin",
        label = "Base (~142 MB · Better accuracy)",
        url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
    ),
    TINY(
        fileName = "ggml-tiny.bin",
        label = "Tiny (~75 MB · Faster)",
        url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
    ),
}

object ModelManager {
    fun getModelFile(context: Context, modelType: WhisperModelType): File {
        val dir = File(context.filesDir, "models")
        if (!dir.exists()) {
            dir.mkdirs()
        }
        return File(dir, modelType.fileName)
    }

    fun isModelDownloaded(context: Context, modelType: WhisperModelType): Boolean {
        val f = getModelFile(context, modelType)
        return f.isFile && f.length() > 10_000_000L
    }

    fun ensureModelDownloaded(
        context: Context,
        modelType: WhisperModelType,
        isCancelled: () -> Boolean,
        onProgress: (Int) -> Unit,
    ): File {
        val target = getModelFile(context, modelType)
        if (target.isFile && target.length() > 10_000_000L) {
            onProgress(100)
            return target
        }

        val tmpFile = File(target.parentFile, "${target.name}.downloading")
        if (tmpFile.exists()) {
            tmpFile.delete()
        }

        var conn: HttpURLConnection? = null
        try {
            var currentUrl = modelType.url
            var redirects = 0
            while (redirects < 5) {
                conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                    instanceFollowRedirects = true
                    connectTimeout = 15_000
                    readTimeout = 30_000
                }
                val code = conn.responseCode
                if (code in 300..399) {
                    val next = conn.getHeaderField("Location") ?: break
                    conn.disconnect()
                    currentUrl = next
                    redirects++
                } else {
                    break
                }
            }

            val activeConn = conn ?: throw IllegalStateException("Could not connect to download model.")
            if (activeConn.responseCode !in 200..299) {
                throw IllegalStateException("Model download failed (HTTP ${activeConn.responseCode}).")
            }

            val totalBytes = activeConn.contentLengthLong.coerceAtLeast(1L)
            var downloaded = 0L
            var lastPct = -1

            activeConn.inputStream.use { input ->
                FileOutputStream(tmpFile).use { output ->
                    val buf = ByteArray(32 * 1024)
                    while (true) {
                        if (isCancelled()) {
                            throw InterruptedException("Download cancelled")
                        }
                        val read = input.read(buf)
                        if (read <= 0) break
                        output.write(buf, 0, read)
                        downloaded += read
                        if (totalBytes > 1L) {
                            val pct = ((downloaded * 100L) / totalBytes).toInt().coerceIn(0, 99)
                            if (pct != lastPct) {
                                lastPct = pct
                                onProgress(pct)
                            }
                        }
                    }
                    output.flush()
                }
            }

            if (target.exists()) target.delete()
            if (!tmpFile.renameTo(target)) {
                tmpFile.copyTo(target, overwrite = true)
                tmpFile.delete()
            }
            onProgress(100)
            return target
        } catch (e: Exception) {
            if (tmpFile.exists()) tmpFile.delete()
            throw e
        } finally {
            conn?.disconnect()
        }
    }
}
