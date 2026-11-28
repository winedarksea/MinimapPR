package com.minimappr.field.ui.start

import com.minimappr.field.models.FieldChainMemberModelState
import com.minimappr.field.models.FieldModelFileState
import com.minimappr.field.ui.settings.ClassifierChainParseResult
import com.minimappr.field.ui.settings.FieldByteSizeText
import com.minimappr.field.ui.settings.FieldModelStateKind
import com.minimappr.field.ui.settings.FieldModelStateLabels
import com.minimappr.field.ui.theme.FieldStatusTone

/** What the Start banner's button does. */
sealed interface StartBannerAction {
    val label: String

    data class DownloadModel(val memberId: String, override val label: String) : StartBannerAction

    /** The saved chain can't be read; Settings reports exactly why. */
    data object OpenSettings : StartBannerAction {
        override val label = "Settings"
    }
}

/** The Start screen's single banner. */
data class StartBanner(val message: String, val tone: FieldStatusTone, val action: StartBannerAction?)

private const val DOWNLOAD_LABEL = "Download"
private const val RETRY_LABEL = "Retry"
private const val UNREADABLE_CHAIN_MESSAGE = "Model settings can't be read. Open Settings to fix them."

/**
 * At most one banner, and only when something blocks use: the first
 * enabled chain member (chain order, so BirdNET before drone detection)
 * whose model is not ready to run. Ready, or a member switched off (itself or via its parent), gives
 * no banner. Permissions are not here: a Start choice asks for them when
 * tapped.
 */
fun selectStartBanner(
    chain: ClassifierChainParseResult,
    modelMembers: List<FieldChainMemberModelState>,
    configuration: StartFlowConfiguration = StartFlowConfiguration(),
): StartBanner? {
    val chainMembers = when (chain) {
        is ClassifierChainParseResult.Parsed -> chain.members
        is ClassifierChainParseResult.Invalid ->
            return StartBanner(UNREADABLE_CHAIN_MESSAGE, FieldStatusTone.PROBLEM, StartBannerAction.OpenSettings)
    }
    for (chainMember in chainMembers.filter { it.enabled }) {
        val model = modelMembers.firstOrNull { it.memberId == chainMember.memberId }
        if (model?.state is FieldModelFileState.Ready) continue
        val noun = configuration.bannerModelNounsByMemberId[chainMember.memberId]
            ?: model?.manifest?.displayName
            ?: chainMember.memberId
        return modelBanner(noun, model)
    }
    return null
}

private fun modelBanner(noun: String, model: FieldChainMemberModelState?): StartBanner {
    val label = FieldModelStateLabels.stateLabel(model)
    return when (label.kind) {
        FieldModelStateKind.DOWNLOAD_AVAILABLE -> {
            val size = model?.manifest?.expectedTotalBytes?.let { ", ${FieldByteSizeText.format(it)}" }.orEmpty()
            StartBanner("$noun not downloaded$size", FieldStatusTone.WARNING, model?.let { StartBannerAction.DownloadModel(it.memberId, DOWNLOAD_LABEL) })
        }
        FieldModelStateKind.FAILED -> StartBanner(
            "$noun download failed. ${(model?.state as? FieldModelFileState.Failed)?.reason.orEmpty()}".trim(),
            FieldStatusTone.PROBLEM,
            model?.takeIf { it.downloadAvailable }?.let { StartBannerAction.DownloadModel(it.memberId, RETRY_LABEL) },
        )
        FieldModelStateKind.NOT_AVAILABLE_ON_THIS_PHONE ->
            StartBanner("$noun is not available on this phone, so those sounds won't be named.", FieldStatusTone.PROBLEM, null)
        FieldModelStateKind.DOWNLOADING, FieldModelStateKind.WAITING_FOR_NETWORK, FieldModelStateKind.VERIFYING ->
            StartBanner("$noun: ${label.text}", label.tone, null)
        FieldModelStateKind.READY -> error("ready models never reach the banner")
    }
}
