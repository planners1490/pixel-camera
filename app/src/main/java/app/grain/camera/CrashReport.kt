package app.grain.camera

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.os.Build
import java.io.File
import java.util.Date

/** Explains how the previous run died (Java/native crash, ANR, low memory) so the user can send it. */
object CrashReport {
    fun install(ctx: Context) {
        val file = File(ctx.filesDir, "java_crash.txt")
        val prev = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { t, e ->
            runCatching { file.writeText("thread=${t.name}\n${e.stackTraceToString()}") }
            prev?.uncaughtException(t, e)
        }
    }

    /** Report for the last abnormal exit, once per exit; null if the last run ended normally. */
    fun previous(ctx: Context): String? {
        val am = ctx.getSystemService(ActivityManager::class.java)
        val info = am.getHistoricalProcessExitReasons(null, 0, 1).firstOrNull() ?: return null
        val prefs = ctx.getSharedPreferences("diag", Context.MODE_PRIVATE)
        if (prefs.getLong("seen", 0L) == info.timestamp) return null
        prefs.edit().putLong("seen", info.timestamp).apply()
        val reason = when (info.reason) {
            ApplicationExitInfo.REASON_CRASH -> "Java 크래시"
            ApplicationExitInfo.REASON_CRASH_NATIVE -> "네이티브 크래시"
            ApplicationExitInfo.REASON_ANR -> "응답 없음(ANR)"
            ApplicationExitInfo.REASON_LOW_MEMORY -> "메모리 부족으로 종료"
            ApplicationExitInfo.REASON_SIGNALED -> "시그널로 종료"
            ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE -> "자원 과다 사용"
            ApplicationExitInfo.REASON_INITIALIZATION_FAILURE -> "초기화 실패"
            else -> return null
        }
        val javaCrash = File(ctx.filesDir, "java_crash.txt")
        val ver = ctx.packageManager.getPackageInfo(ctx.packageName, 0).versionName
        return buildString {
            appendLine("Grain $ver · ${Build.MODEL} · ${Build.DISPLAY}")
            appendLine("$reason (reason=${info.reason}, status=${info.status})")
            appendLine("설명: ${info.description}")
            appendLine("시각: ${Date(info.timestamp)} · PSS ${info.pss / 1024} MB · RSS ${info.rss / 1024} MB")
            if (info.reason == ApplicationExitInfo.REASON_ANR) {
                info.traceInputStream?.bufferedReader()?.use { appendLine(it.readText().take(6000)) }
            }
            if (info.reason == ApplicationExitInfo.REASON_CRASH_NATIVE) {
                // tombstone is a protobuf; its readable strings (signal, abort message, backtrace symbols) are enough to diagnose
                runCatching { info.traceInputStream?.use { appendLine("--- 네이티브 스택\n" + strings(it.readBytes())) } }
            }
            if (javaCrash.exists()) {
                appendLine("--- Java 스택")
                appendLine(javaCrash.readText().take(6000))
                javaCrash.delete()
            }
            appendLine("--- 로그")
            append(ownLogs())
        }
    }

    private fun strings(b: ByteArray): String {
        val out = LinkedHashSet<String>()
        val cur = StringBuilder()
        for (x in b) {
            val c = x.toInt() and 0xff
            if (c in 0x20..0x7e) cur.append(c.toChar()) else {
                if (cur.length >= 6) out += cur.toString()
                cur.setLength(0)
            }
        }
        return out.filter { "/system/" !in it || "grain" in it }.take(120).joinToString("\n")
    }

    // apps may read their own uid's log lines, including the crash buffer of the previous process
    private fun ownLogs(): String = runCatching {
        val p = ProcessBuilder("logcat", "-d", "-b", "main,crash", "-t", "400", "-v", "time").redirectErrorStream(true).start()
        p.inputStream.bufferedReader().use { it.readText() }
            .lines().filter { "Grain" in it || "AndroidRuntime" in it || "libc" in it || "Camera" in it }
            .takeLast(150).joinToString("\n")
    }.getOrElse { "로그 읽기 실패: ${it.message}" }
}
