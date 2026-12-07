package com.minimappr.field.android.debug

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.media.AudioAttributes
import android.media.MediaPlayer
import android.os.SystemClock
import android.util.Log
import java.io.File

private const val LOG_TAG = "DebugAudioPlayback"
private const val ACTION_PLAY_AUDIO = "com.minimappr.field.PLAY_AUDIO"
private const val EXTRA_FILE_NAME = "file"
private const val EXTRA_SPEAKER_CHANNEL = "channel"
private const val SPEAKER_CHANNEL_LEFT = "left"
private const val SPEAKER_CHANNEL_RIGHT = "right"

/**
 * Debug-only laptop-driven playback for live array tests
 * (`am broadcast -n com.minimappr.field/.android.debug.DebugAudioPlaybackReceiver
 *  -a com.minimappr.field.PLAY_AUDIO --es file pink.wav --es channel right`).
 *
 * Plays `<external files dir>/<file>` (adb can push there without storage
 * permissions). `channel` mutes the other stereo side so a phone with two
 * speakers emits from one known point (Pixel bottom speaker = right). Logs
 * the wall-clock and elapsed-realtime start so the laptop can bound latency.
 * goAsync keeps the process alive until playback completes (clips < ~9 s).
 */
class DebugAudioPlaybackReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action != ACTION_PLAY_AUDIO) return
        val fileName = intent.getStringExtra(EXTRA_FILE_NAME)
        if (fileName == null) {
            Log.w(LOG_TAG, "no file extra")
            return
        }
        val audioFile = File(context.getExternalFilesDir(null), fileName)
        if (!audioFile.isFile) {
            Log.w(LOG_TAG, "missing ${audioFile.absolutePath}")
            return
        }
        val (leftVolume, rightVolume) = when (intent.getStringExtra(EXTRA_SPEAKER_CHANNEL)) {
            SPEAKER_CHANNEL_LEFT -> 1f to 0f
            SPEAKER_CHANNEL_RIGHT -> 0f to 1f
            else -> 1f to 1f
        }
        val pendingResult = goAsync()
        val player = MediaPlayer()
        try {
            player.setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                    .build(),
            )
            player.setDataSource(audioFile.absolutePath)
            player.prepare()
            player.setVolume(leftVolume, rightVolume)
            player.setOnCompletionListener {
                Log.i(LOG_TAG, "done $fileName wall_ms=${System.currentTimeMillis()}")
                it.release()
                pendingResult.finish()
            }
            player.start()
            Log.i(LOG_TAG, "start $fileName wall_ms=${System.currentTimeMillis()} elapsed_ms=${SystemClock.elapsedRealtime()} vol=$leftVolume/$rightVolume")
        } catch (error: Exception) {
            Log.e(LOG_TAG, "playback failed for $fileName", error)
            player.release()
            pendingResult.finish()
        }
    }
}
