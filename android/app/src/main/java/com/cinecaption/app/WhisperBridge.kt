package com.cinecaption.app

data class SubtitleCue(
    val startMs: Long,
    val endMs: Long,
    val text: String,
)

class WhisperBridge {
    @Volatile
    private var progressListener: ((Int) -> Unit)? = null

    fun initContext(modelPath: String): Long = nativeInitContext(modelPath)

    fun freeContext(ctxPtr: Long) = nativeFreeContext(ctxPtr)

    fun createCancelFlag(): Long = nativeCreateCancelFlag()

    fun setCancelled(flagPtr: Long, cancelled: Boolean) = nativeSetCancelled(flagPtr, cancelled)

    fun freeCancelFlag(flagPtr: Long) = nativeFreeCancelFlag(flagPtr)

    fun detectLanguage(
        ctxPtr: Long,
        audioSample: FloatArray,
        threads: Int,
        allowedLanguages: Array<String>,
    ): String = nativeDetectLanguage(ctxPtr, audioSample, threads, allowedLanguages)

    fun transcribe(
        ctxPtr: Long,
        audioSamples: FloatArray,
        sourceLanguage: String,
        translateToEnglish: Boolean,
        threads: Int,
        cancelFlagPtr: Long,
        onProgress: (Int) -> Unit,
    ): List<SubtitleCue> {
        progressListener = onProgress
        return try {
            nativeTranscribe(
                ctxPtr,
                audioSamples,
                sourceLanguage,
                translateToEnglish,
                threads,
                cancelFlagPtr,
            ).toList()
        } finally {
            progressListener = null
        }
    }

    @Suppress("unused")
    fun onNativeProgress(progress: Int) {
        progressListener?.invoke(progress)
    }

    private external fun nativeInitContext(modelPath: String): Long
    private external fun nativeFreeContext(ctxPtr: Long)
    private external fun nativeCreateCancelFlag(): Long
    private external fun nativeSetCancelled(flagPtr: Long, cancelled: Boolean)
    private external fun nativeFreeCancelFlag(flagPtr: Long)
    private external fun nativeDetectLanguage(
        ctxPtr: Long,
        audioSample: FloatArray,
        nThreads: Int,
        allowedLangs: Array<String>,
    ): String

    private external fun nativeTranscribe(
        ctxPtr: Long,
        audioSamples: FloatArray,
        sourceLang: String,
        translateToEnglish: Boolean,
        nThreads: Int,
        cancelFlagPtr: Long,
    ): Array<SubtitleCue>

    companion object {
        init {
            System.loadLibrary("cinewhisper")
        }
    }
}
