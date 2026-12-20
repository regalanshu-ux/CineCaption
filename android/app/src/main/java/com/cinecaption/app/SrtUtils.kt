package com.cinecaption.app

import java.util.Locale
import kotlin.math.max

object SrtUtils {
    const val DEFAULT_SHIFT_MS = -5000L

    private val HALLUCINATIONS = setOf(
        "thank you",
        "thank you.",
        "thank you!",
        "thank you for watching",
        "thank you for watching.",
        "thanks for watching",
        "thanks for watching.",
        "bye",
        "bye.",
        "you",
        "...",
        ".",
    )

    private val BRACKET_NOISE = Regex("""^[\[\(]\s*(music|applause|laughter|silence|noise)\s*[\]\)]$""", RegexOption.IGNORE_CASE)
    private val NON_SPEECH = Regex("""^[\s\p{Punct}♪♫\[\]()]+$""")
    private val HTML_TAGS = Regex("""<[^>]+>""")

    fun isHallucination(text: String): Boolean {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return true
        if (NON_SPEECH.matches(trimmed) || BRACKET_NOISE.matches(trimmed)) return true
        return trimmed.lowercase(Locale.ROOT) in HALLUCINATIONS
    }

    fun applyTimeShift(
        cues: List<SubtitleCue>,
        shiftMs: Long = DEFAULT_SHIFT_MS,
    ): List<SubtitleCue> {
        val out = ArrayList<SubtitleCue>(cues.size)
        for (cue in cues) {
            val cleaned = cue.text.trim()
            if (isHallucination(cleaned)) continue

            var start = cue.startMs + shiftMs
            var end = cue.endMs + shiftMs
            if (end <= 0L) continue
            start = max(0L, start)
            end = max(start + 350L, end)

            if (out.isNotEmpty() && start < out.last().endMs) {
                start = out.last().endMs
                if (end <= start) {
                    end = start + 350L
                }
            }
            out.add(SubtitleCue(start, end, cleaned))
        }
        return out
    }

    fun formatTimestamp(ms: Long): String {
        val clamped = max(0L, ms)
        val millis = clamped % 1000L
        val totalSec = clamped / 1000L
        val sec = totalSec % 60L
        val totalMin = totalSec / 60L
        val min = totalMin % 60L
        val hrs = totalMin / 60L
        return String.format(Locale.US, "%02d:%02d:%02d,%03d", hrs, min, sec, millis)
    }

    fun cuesToSrt(cues: List<SubtitleCue>): String {
        val sb = StringBuilder()
        var idx = 1
        for (cue in cues) {
            val text = cue.text.trim()
            if (text.isEmpty()) continue
            sb.append(idx++).append('\n')
            sb.append(formatTimestamp(cue.startMs))
                .append(" --> ")
                .append(formatTimestamp(cue.endMs))
                .append('\n')
            sb.append(text).append("\n\n")
        }
        return sb.toString()
    }

    fun parseSrt(rawContent: String): List<SubtitleCue> {
        val normalized = rawContent
            .removePrefix("\uFEFF")
            .replace("\r\n", "\n")
            .replace('\r', '\n')
        val blocks = normalized.split(Regex("""\n\s*\n"""))
        val cues = ArrayList<SubtitleCue>()

        for (block in blocks) {
            val lines = block.split('\n').map { it.trim() }.filter { it.isNotEmpty() }
            if (lines.isEmpty()) continue
            val timeIdx = lines.indexOfFirst { it.contains("-->") }
            if (timeIdx == -1) continue
            val arrowParts = lines[timeIdx].split("-->")
            if (arrowParts.size < 2) continue

            val start = parseTimestampMs(arrowParts[0]) ?: continue
            val endToken = arrowParts[1].trim().split(Regex("""\s+""")).firstOrNull() ?: continue
            val end = parseTimestampMs(endToken) ?: continue
            val text = lines.drop(timeIdx + 1)
                .joinToString(" ")
                .replace(HTML_TAGS, "")
                .trim()
            if (text.isNotEmpty()) {
                cues.add(SubtitleCue(start, max(start + 100L, end), text))
            }
        }
        cues.sortBy { it.startMs }
        return cues
    }

    private fun parseTimestampMs(raw: String): Long? {
        val cleaned = raw.trim().replace(',', '.')
        val parts = cleaned.split(':')
        return try {
            when (parts.size) {
                3 -> {
                    val h = parts[0].toLong()
                    val m = parts[1].toLong()
                    val sMs = (parts[2].toDouble() * 1000.0).toLong()
                    h * 3_600_000L + m * 60_000L + sMs
                }
                2 -> {
                    val m = parts[0].toLong()
                    val sMs = (parts[1].toDouble() * 1000.0).toLong()
                    m * 60_000L + sMs
                }
                else -> null
            }
        } catch (_: NumberFormatException) {
            null
        }
    }

    fun findCueAtTime(cues: List<SubtitleCue>, positionMs: Long): SubtitleCue? {
        var low = 0
        var high = cues.size - 1
        while (low <= high) {
            val mid = (low + high) ushr 1
            val cue = cues[mid]
            when {
                positionMs < cue.startMs -> high = mid - 1
                positionMs > cue.endMs -> low = mid + 1
                else -> return cue
            }
        }
        return null
    }
}
