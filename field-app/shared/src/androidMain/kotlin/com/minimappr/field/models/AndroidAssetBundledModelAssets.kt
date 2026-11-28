package com.minimappr.field.models

import android.content.Context
import android.content.pm.PackageManager
import android.content.res.AssetManager
import android.os.Build
import java.io.IOException
import java.io.InputStream

/** APK assets as a [FieldBundledModelAssets]; an APK without model assets simply contains nothing. */
class AndroidAssetBundledModelAssets(context: Context) : FieldBundledModelAssets {
    private val assetManager: AssetManager = context.assets

    /** `lastUpdateTime` changes on every install or update, so a new APK's models are always re-extracted. */
    override val bundleVersionTag: String = installedPackageLastUpdateTime(context).toString()

    private fun installedPackageLastUpdateTime(context: Context): Long =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            context.packageManager.getPackageInfo(context.packageName, PackageManager.PackageInfoFlags.of(0)).lastUpdateTime
        } else {
            @Suppress("DEPRECATION")
            context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime
        }

    override fun contains(assetPath: String): Boolean {
        val parent = assetPath.substringBeforeLast('/', missingDelimiterValue = "")
        val name = assetPath.substringAfterLast('/')
        return try {
            assetManager.list(parent)?.contains(name) == true
        } catch (failure: IOException) {
            false
        }
    }

    override fun open(assetPath: String): InputStream = assetManager.open(assetPath, AssetManager.ACCESS_STREAMING)
}
