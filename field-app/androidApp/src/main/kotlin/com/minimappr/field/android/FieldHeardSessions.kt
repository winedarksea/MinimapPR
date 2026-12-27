package com.minimappr.field.android

import android.content.Context
import android.text.format.DateFormat
import android.text.format.DateUtils
import android.util.Log
import com.minimappr.field.heard.FileHeardSessionStore
import com.minimappr.field.heard.HeardSessionKeeper
import com.minimappr.field.ui.heard.FieldClockText
import java.io.File
import java.util.Date

private const val LOG_TAG = "FieldHeardSessions"
private const val HEARD_SESSION_FILE_NAME = "heard-session.txt"

/** The process's one [HeardSessionKeeper]: the service fills it, the activity shows it. */
object FieldHeardSessionHolder {
    @Volatile private var keeper: HeardSessionKeeper? = null

    fun keeper(context: Context): HeardSessionKeeper = keeper ?: synchronized(this) {
        keeper ?: HeardSessionKeeper(FileHeardSessionStore(File(context.applicationContext.noBackupFilesDir, HEARD_SESSION_FILE_NAME))) { Log.w(LOG_TAG, it) }
            .also { keeper = it }
    }
}

/** [context] decides the 12- or 24-hour style and the language. */
class AndroidClockText(private val context: Context) : FieldClockText {
    override fun timeOfDay(unixMs: Long): String = DateFormat.getTimeFormat(context).format(Date(unixMs))

    override fun dateAndTimeRange(startUnixMs: Long, endUnixMs: Long): String =
        DateUtils.formatDateRange(context, startUnixMs, endUnixMs, DateUtils.FORMAT_SHOW_DATE or DateUtils.FORMAT_SHOW_TIME)
}
