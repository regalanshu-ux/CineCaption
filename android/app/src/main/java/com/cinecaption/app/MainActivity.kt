package com.cinecaption.app

import android.content.Context
import android.content.pm.ActivityInfo
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.OpenableColumns
import android.util.TypedValue
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.OptIn
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.lifecycleScope
import androidx.media3.common.MediaItem
import androidx.media3.common.Player
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.DefaultRenderersFactory
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.exoplayer.audio.AudioSink
import androidx.media3.exoplayer.audio.DefaultAudioSink
import androidx.media3.ui.PlayerView
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.BufferedReader
import java.io.InputStreamReader
import kotlin.math.max
import kotlin.math.min

class MainActivity : AppCompatActivity() {

    private data class LanguageOption(val code: String, val label: String)

    private val sourceLanguages = listOf(
        LanguageOption("auto", "Auto (RU/NL/IT/DE/ES)"),
        LanguageOption("ru", "Russian"),
        LanguageOption("nl", "Dutch"),
        LanguageOption("it", "Italian"),
        LanguageOption("de", "German"),
        LanguageOption("es", "Spanish"),
    )

    private val movieAllowedAuto = arrayOf("ru", "nl", "it", "de", "es")
    private val languageDisplayNames = mapOf(
        "ru" to "Russian",
        "nl" to "Dutch",
        "it" to "Italian",
        "de" to "German",
        "es" to "Spanish",
        "en" to "English",
    )

    private lateinit var topControls: LinearLayout
    private lateinit var bottomControls: LinearLayout
    private lateinit var playerView: PlayerView
    private lateinit var emptyOverlay: LinearLayout
    private lateinit var subtitleOverlay: TextView
    private lateinit var movieTitleText: TextView
    private lateinit var statusText: TextView
    private lateinit var progressBar: ProgressBar
    private lateinit var sourceLangSpinner: Spinner
    private lateinit var modelSpinner: Spinner
    private lateinit var stereoSpinner: Spinner
    private lateinit var generateBtn: Button
    private lateinit var createSrtOnlyBtn: Button
    private lateinit var cancelBtn: Button
    private lateinit var seekBackBtn: Button
    private lateinit var playPauseBtn: Button
    private lateinit var seekFwdBtn: Button
    private lateinit var fullscreenBtn: Button
    private lateinit var syncEarlierBtn: Button
    private lateinit var syncLaterBtn: Button
    private lateinit var syncOffsetText: TextView
    private lateinit var fontDownBtn: Button
    private lateinit var fontUpBtn: Button
    private lateinit var loadSrtBtn: Button
    private lateinit var saveSrtBtn: Button
    private lateinit var exitFullscreenBtn: Button

    private var player: ExoPlayer? = null
    private val stereoProcessor = StereoModeAudioProcessor()
    private val whisperBridge = WhisperBridge()

    private var currentVideoUri: Uri? = null
    private var currentMovieBaseName: String = "movie"
    private var cues: List<SubtitleCue> = emptyList()
    private var syncOffsetMs: Long = 0L
    private var subtitleFontSp: Float = 20f
    private var isFullscreen: Boolean = false
    private var lastSubtitleShown: String = ""

    private var generationJob: Job? = null
    @Volatile
    private var cancelRequested: Boolean = false
    private var nativeCancelFlagPtr: Long = 0L

    private val uiHandler = Handler(Looper.getMainLooper())
    private val subtitleTicker = object : Runnable {
        override fun run() {
            updateSubtitleOverlay()
            uiHandler.postDelayed(this, 100L)
        }
    }

    private val openVideoLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) {
                loadVideo(uri)
            }
        }

    private val createSrtVideoLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) {
                startSrtOnlyFlow(uri)
            }
        }

    private val openSrtLauncher =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) {
                loadSrtFromUri(uri)
            }
        }

    private val createSrtLauncher =
        registerForActivityResult(ActivityResultContracts.CreateDocument("application/x-subrip")) { uri ->
            if (uri != null) {
                saveSrtToUri(uri)
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        bindViews()
        setupSpinners()
        setupPlayer()
        setupListeners()

        onBackPressedDispatcher.addCallback(
            this,
            object : OnBackPressedCallback(true) {
                override fun handleOnBackPressed() {
                    if (isFullscreen) {
                        setFullscreen(false)
                    } else {
                        isEnabled = false
                        onBackPressedDispatcher.onBackPressed()
                    }
                }
            },
        )
    }

    private fun bindViews() {
        topControls = findViewById(R.id.topControls)
        bottomControls = findViewById(R.id.bottomControls)
        playerView = findViewById(R.id.playerView)
        emptyOverlay = findViewById(R.id.emptyOverlay)
        subtitleOverlay = findViewById(R.id.subtitleOverlay)
        movieTitleText = findViewById(R.id.movieTitleText)
        statusText = findViewById(R.id.statusText)
        progressBar = findViewById(R.id.progressBar)
        sourceLangSpinner = findViewById(R.id.sourceLangSpinner)
        modelSpinner = findViewById(R.id.modelSpinner)
        stereoSpinner = findViewById(R.id.stereoSpinner)
        generateBtn = findViewById(R.id.generateBtn)
        createSrtOnlyBtn = findViewById(R.id.createSrtOnlyBtn)
        cancelBtn = findViewById(R.id.cancelBtn)
        seekBackBtn = findViewById(R.id.seekBackBtn)
        playPauseBtn = findViewById(R.id.playPauseBtn)
        seekFwdBtn = findViewById(R.id.seekFwdBtn)
        fullscreenBtn = findViewById(R.id.fullscreenBtn)
        syncEarlierBtn = findViewById(R.id.syncEarlierBtn)
        syncLaterBtn = findViewById(R.id.syncLaterBtn)
        syncOffsetText = findViewById(R.id.syncOffsetText)
        fontDownBtn = findViewById(R.id.fontDownBtn)
        fontUpBtn = findViewById(R.id.fontUpBtn)
        loadSrtBtn = findViewById(R.id.loadSrtBtn)
        saveSrtBtn = findViewById(R.id.saveSrtBtn)
        exitFullscreenBtn = findViewById(R.id.exitFullscreenBtn)
    }

    private fun setupSpinners() {
        sourceLangSpinner.adapter = ArrayAdapter(
            this,
            android.R.layout.simple_spinner_dropdown_item,
            sourceLanguages.map { it.label },
        )
        modelSpinner.adapter = ArrayAdapter(
            this,
            android.R.layout.simple_spinner_dropdown_item,
            WhisperModelType.entries.map { it.label },
        )
        stereoSpinner.adapter = ArrayAdapter(
            this,
            android.R.layout.simple_spinner_dropdown_item,
            StereoMode.entries.map { it.label },
        )
        stereoSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, pos: Int, id: Long) {
                stereoProcessor.mode = StereoMode.entries[pos]
            }

            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
    }

    @OptIn(UnstableApi::class)
    private fun setupPlayer() {
        val renderersFactory = object : DefaultRenderersFactory(this) {
            override fun buildAudioSink(
                context: Context,
                enableFloatOutput: Boolean,
                enableAudioTrackPlaybackParams: Boolean,
            ): AudioSink {
                return DefaultAudioSink.Builder(context)
                    .setAudioProcessors(arrayOf(stereoProcessor))
                    .build()
            }
        }

        player = ExoPlayer.Builder(this, renderersFactory).build().apply {
            addListener(object : Player.Listener {
                override fun onIsPlayingChanged(isPlaying: Boolean) {
                    playPauseBtn.text = if (isPlaying) getString(R.string.pause) else getString(R.string.play)
                }

                override fun onPositionDiscontinuity(
                    oldPosition: Player.PositionInfo,
                    newPosition: Player.PositionInfo,
                    reason: Int,
                ) {
                    updateSubtitleOverlay()
                }
            })
        }

        playerView.player = player
        playerView.setFullscreenButtonClickListener {
            setFullscreen(!isFullscreen)
        }
        playerView.setControllerVisibilityListener(
            PlayerView.ControllerVisibilityListener { visibility ->
                if (isFullscreen) {
                    exitFullscreenBtn.visibility = visibility
                }
            },
        )
    }

    private fun setupListeners() {
        val pickMovie = View.OnClickListener {
            openVideoLauncher.launch(arrayOf("video/*"))
        }
        val pickForSrtOnly = View.OnClickListener {
            createSrtVideoLauncher.launch(arrayOf("video/*"))
        }
        findViewById<Button>(R.id.openMovieBtn).setOnClickListener(pickMovie)
        findViewById<Button>(R.id.emptyPickBtn).setOnClickListener(pickMovie)
        createSrtOnlyBtn.setOnClickListener(pickForSrtOnly)
        findViewById<Button>(R.id.emptyCreateSrtBtn).setOnClickListener(pickForSrtOnly)

        generateBtn.setOnClickListener {
            val uri = currentVideoUri ?: return@setOnClickListener
            startOfflineSubtitleGeneration(uri, exportSrtOnly = false)
        }
        cancelBtn.setOnClickListener { cancelGeneration() }

        seekBackBtn.setOnClickListener { seekBy(-10_000L) }
        seekFwdBtn.setOnClickListener { seekBy(10_000L) }
        playPauseBtn.setOnClickListener {
            val exo = player ?: return@setOnClickListener
            if (exo.isPlaying) exo.pause() else exo.play()
        }

        fullscreenBtn.setOnClickListener { setFullscreen(!isFullscreen) }
        exitFullscreenBtn.setOnClickListener { setFullscreen(false) }

        syncEarlierBtn.setOnClickListener { adjustSync(-500L) }
        syncLaterBtn.setOnClickListener { adjustSync(500L) }

        fontDownBtn.setOnClickListener {
            subtitleFontSp = max(14f, subtitleFontSp - 2f)
            subtitleOverlay.setTextSize(TypedValue.COMPLEX_UNIT_SP, subtitleFontSp)
        }
        fontUpBtn.setOnClickListener {
            subtitleFontSp = min(36f, subtitleFontSp + 2f)
            subtitleOverlay.setTextSize(TypedValue.COMPLEX_UNIT_SP, subtitleFontSp)
        }

        loadSrtBtn.setOnClickListener {
            openSrtLauncher.launch(arrayOf("*/*"))
        }
        saveSrtBtn.setOnClickListener {
            if (cues.isEmpty()) {
                Toast.makeText(this, "Generate or load subtitles first.", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            createSrtLauncher.launch("${currentMovieBaseName}.en.srt")
        }
    }

    private fun loadVideo(uri: Uri) {
        currentVideoUri = uri
        val fileName = resolveFileName(uri)
        currentMovieBaseName = fileName.substringBeforeLast('.', fileName).ifBlank { "movie" }
        movieTitleText.text = fileName
        emptyOverlay.visibility = View.GONE
        generateBtn.isEnabled = true
        seekBackBtn.isEnabled = true
        playPauseBtn.isEnabled = true
        seekFwdBtn.isEnabled = true
        fullscreenBtn.isEnabled = true

        cues = emptyList()
        syncOffsetMs = 0L
        syncOffsetText.text = "0.0s"
        saveSrtBtn.isEnabled = false
        lastSubtitleShown = ""
        subtitleOverlay.visibility = View.GONE
        statusText.text = getString(R.string.status_video_ready)

        player?.apply {
            setMediaItem(MediaItem.fromUri(uri))
            prepare()
            playWhenReady = true
        }
    }

    private fun startSrtOnlyFlow(uri: Uri) {
        if (generationJob?.isActive == true) {
            Toast.makeText(this, "Subtitle generation is already running.", Toast.LENGTH_SHORT).show()
            return
        }
        player?.pause()
        val fileName = resolveFileName(uri)
        currentMovieBaseName = fileName.substringBeforeLast('.', fileName).ifBlank { "movie" }
        movieTitleText.text = "$fileName (.SRT only)"
        cues = emptyList()
        syncOffsetMs = 0L
        syncOffsetText.text = "0.0s"
        saveSrtBtn.isEnabled = false
        startOfflineSubtitleGeneration(uri, exportSrtOnly = true)
    }

    private fun startOfflineSubtitleGeneration(videoUri: Uri, exportSrtOnly: Boolean) {
        if (generationJob?.isActive == true) return

        val selectedSource = sourceLanguages[sourceLangSpinner.selectedItemPosition].code
        val selectedModel = WhisperModelType.entries[modelSpinner.selectedItemPosition]

        cancelRequested = false
        if (nativeCancelFlagPtr != 0L) {
            whisperBridge.freeCancelFlag(nativeCancelFlagPtr)
        }
        nativeCancelFlagPtr = whisperBridge.createCancelFlag()

        generateBtn.isEnabled = false
        createSrtOnlyBtn.isEnabled = false
        cancelBtn.visibility = View.VISIBLE
        progressBar.visibility = View.VISIBLE
        progressBar.progress = 2

        generationJob = lifecycleScope.launch {
            try {
                val modelFile = withContext(Dispatchers.IO) {
                    val alreadyPresent = ModelManager.isModelDownloaded(this@MainActivity, selectedModel)
                    if (!alreadyPresent) {
                        withContext(Dispatchers.Main) {
                            statusText.text = "Downloading offline AI model (${selectedModel.fileName})…"
                        }
                    }
                    ModelManager.ensureModelDownloaded(
                        context = this@MainActivity,
                        modelType = selectedModel,
                        isCancelled = { cancelRequested },
                        onProgress = { pct ->
                            runOnUiThread {
                                progressBar.progress = (pct * 0.15f).toInt().coerceIn(2, 15)
                                if (!alreadyPresent) {
                                    statusText.text = "Downloading offline model… $pct%"
                                }
                            }
                        },
                    )
                }

                if (cancelRequested) throw InterruptedException("Cancelled")

                withContext(Dispatchers.Main) {
                    statusText.text = "Extracting audio track from video…"
                    progressBar.progress = 16
                }

                val audioSamples = withContext(Dispatchers.IO) {
                    AudioExtractor.extract16kMonoFloat(
                        context = this@MainActivity,
                        uri = videoUri,
                        isCancelled = { cancelRequested },
                        onProgress = { pct ->
                            runOnUiThread {
                                progressBar.progress = 16 + (pct * 0.18f).toInt()
                            }
                        },
                    )
                }

                if (cancelRequested) throw InterruptedException("Cancelled")

                withContext(Dispatchers.Main) {
                    statusText.text = "Loading offline speech engine…"
                    progressBar.progress = 35
                }

                val (detectedLang, generatedCues) = withContext(Dispatchers.IO) {
                    val ctx = whisperBridge.initContext(modelFile.absolutePath)
                    if (ctx == 0L) {
                        throw IllegalStateException("Could not load Whisper model on device.")
                    }
                    try {
                        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
                        val resolvedLang = if (selectedSource == "auto") {
                            runOnUiThread { statusText.text = "Detecting spoken language…" }
                            val sample = AudioExtractor.extractVoicedSample(audioSamples)
                            whisperBridge.detectLanguage(ctx, sample, threads, movieAllowedAuto)
                        } else {
                            selectedSource
                        }

                        val langName = languageDisplayNames[resolvedLang] ?: resolvedLang
                        runOnUiThread {
                            statusText.text = "Translating ($langName → English)… 0%"
                            progressBar.progress = 40
                        }

                        val rawCues = whisperBridge.transcribe(
                            ctxPtr = ctx,
                            audioSamples = audioSamples,
                            sourceLanguage = resolvedLang,
                            translateToEnglish = true,
                            threads = threads,
                            cancelFlagPtr = nativeCancelFlagPtr,
                            onProgress = { pct ->
                                runOnUiThread {
                                    progressBar.progress = 40 + (pct * 0.58f).toInt()
                                    statusText.text = "Translating ($langName → English)… $pct%"
                                }
                            },
                        )

                        val shifted = SrtUtils.applyTimeShift(rawCues, SrtUtils.DEFAULT_SHIFT_MS)
                        Pair(langName, shifted)
                    } finally {
                        whisperBridge.freeContext(ctx)
                    }
                }

                if (cancelRequested) throw InterruptedException("Cancelled")

                cues = generatedCues
                syncOffsetMs = 0L
                syncOffsetText.text = "0.0s"
                saveSrtBtn.isEnabled = cues.isNotEmpty()
                progressBar.progress = 100
                statusText.text = if (cues.isEmpty()) {
                    "No spoken dialogue detected ($detectedLang)."
                } else if (exportSrtOnly) {
                    "English .SRT ready ($detectedLang · ${cues.size} lines). Choose where to save."
                } else {
                    "Synced $detectedLang → English (${cues.size} lines)"
                }
                if (!exportSrtOnly) {
                    updateSubtitleOverlay()
                } else if (cues.isNotEmpty()) {
                    createSrtLauncher.launch("${currentMovieBaseName}.en.srt")
                }
            } catch (_: InterruptedException) {
                statusText.text = "Subtitle generation cancelled."
            } catch (error: Exception) {
                statusText.text = "Error: ${error.message ?: "Failed generating subtitles"}"
            } finally {
                if (nativeCancelFlagPtr != 0L) {
                    whisperBridge.freeCancelFlag(nativeCancelFlagPtr)
                    nativeCancelFlagPtr = 0L
                }
                generateBtn.isEnabled = currentVideoUri != null
                createSrtOnlyBtn.isEnabled = true
                cancelBtn.visibility = View.GONE
                progressBar.visibility = View.GONE
            }
        }
    }

    private fun cancelGeneration() {
        cancelRequested = true
        if (nativeCancelFlagPtr != 0L) {
            whisperBridge.setCancelled(nativeCancelFlagPtr, true)
        }
        statusText.text = "Cancelling…"
    }

    private fun loadSrtFromUri(uri: Uri) {
        try {
            val content = contentResolver.openInputStream(uri)?.use { stream ->
                BufferedReader(InputStreamReader(stream, Charsets.UTF_8)).readText()
            } ?: throw IllegalStateException("Could not open subtitle file.")
            val parsed = SrtUtils.parseSrt(content)
            if (parsed.isEmpty()) {
                throw IllegalStateException("No valid cues found in that .srt file.")
            }
            cues = parsed
            syncOffsetMs = 0L
            syncOffsetText.text = "0.0s"
            saveSrtBtn.isEnabled = true
            statusText.text = "Loaded ${resolveFileName(uri)} (${cues.size} lines)"
            updateSubtitleOverlay()
        } catch (error: Exception) {
            Toast.makeText(this, error.message ?: "Failed loading .srt", Toast.LENGTH_LONG).show()
        }
    }

    private fun saveSrtToUri(uri: Uri) {
        try {
            val shiftedForExport = if (syncOffsetMs == 0L) {
                cues
            } else {
                SrtUtils.applyTimeShift(cues, syncOffsetMs)
            }
            val srtText = SrtUtils.cuesToSrt(shiftedForExport)
            contentResolver.openOutputStream(uri)?.use { out ->
                out.write(srtText.toByteArray(Charsets.UTF_8))
            }
            Toast.makeText(this, "Saved .SRT (${shiftedForExport.size} lines)", Toast.LENGTH_SHORT).show()
        } catch (error: Exception) {
            Toast.makeText(this, "Could not save .SRT: ${error.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun seekBy(deltaMs: Long) {
        val exo = player ?: return
        val dur = exo.duration.takeIf { it > 0 } ?: Long.MAX_VALUE
        val target = (exo.currentPosition + deltaMs).coerceIn(0L, dur)
        exo.seekTo(target)
        updateSubtitleOverlay()
    }

    private fun adjustSync(deltaMs: Long) {
        syncOffsetMs += deltaMs
        val sec = syncOffsetMs / 1000.0
        syncOffsetText.text = String.format("%s%.1fs", if (sec > 0) "+" else "", sec)
        lastSubtitleShown = ""
        updateSubtitleOverlay()
    }

    private fun updateSubtitleOverlay() {
        val exo = player ?: return
        if (cues.isEmpty()) {
            if (subtitleOverlay.visibility != View.GONE) {
                subtitleOverlay.visibility = View.GONE
            }
            return
        }
        val lookupMs = max(0L, exo.currentPosition - syncOffsetMs)
        val active = SrtUtils.findCueAtTime(cues, lookupMs)
        val nextText = active?.text ?: ""
        if (nextText != lastSubtitleShown) {
            lastSubtitleShown = nextText
            if (nextText.isEmpty()) {
                subtitleOverlay.visibility = View.GONE
            } else {
                subtitleOverlay.text = nextText
                subtitleOverlay.visibility = View.VISIBLE
            }
        }
    }

    private fun setFullscreen(fullscreen: Boolean) {
        isFullscreen = fullscreen
        val insetsController = WindowCompat.getInsetsController(window, window.decorView)
        insetsController.systemBarsBehavior =
            WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE

        if (fullscreen) {
            topControls.visibility = View.GONE
            bottomControls.visibility = View.GONE
            exitFullscreenBtn.visibility = View.VISIBLE
            insetsController.hide(WindowInsetsCompat.Type.systemBars())
            requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE
        } else {
            topControls.visibility = View.VISIBLE
            bottomControls.visibility = View.VISIBLE
            exitFullscreenBtn.visibility = View.GONE
            insetsController.show(WindowInsetsCompat.Type.systemBars())
            requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
        }
    }

    private fun resolveFileName(uri: Uri): String {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) {
                val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (idx >= 0) {
                    val name = cursor.getString(idx)
                    if (!name.isNullOrBlank()) return name
                }
            }
        }
        return uri.lastPathSegment?.substringAfterLast('/') ?: "movie"
    }

    override fun onStart() {
        super.onStart()
        uiHandler.post(subtitleTicker)
    }

    override fun onStop() {
        super.onStop()
        uiHandler.removeCallbacks(subtitleTicker)
        player?.pause()
    }

    override fun onDestroy() {
        super.onDestroy()
        generationJob?.cancel()
        if (nativeCancelFlagPtr != 0L) {
            whisperBridge.freeCancelFlag(nativeCancelFlagPtr)
            nativeCancelFlagPtr = 0L
        }
        player?.release()
        player = null
    }
}
