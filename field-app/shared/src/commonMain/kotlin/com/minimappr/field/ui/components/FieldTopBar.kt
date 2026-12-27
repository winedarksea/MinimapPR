package com.minimappr.field.ui.components

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.addPathNodes
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.minimappr.field.ui.theme.FieldSpacing
import com.minimappr.field.ui.theme.fieldScreenInsetsPadding

/** [onBack] does what the system's Back does on the same screen. */
data class FieldTopBarBack(val onBack: () -> Unit, val testTag: String)

/** A text action at the end of the bar ("Settings"). */
data class FieldTopBarAction(val label: String, val onClick: () -> Unit, val testTag: String)

/** The only word for it, spoken; on screen it is an arrow. */
const val FIELD_BACK_SPOKEN_LABEL = "Back"

private val iconSize = 24.dp
private const val ICON_VIEWPORT = 24f

/** Drawn here because the app has no icon library. Mirrored in right-to-left languages. */
private val BackArrow: ImageVector by lazy {
    ImageVector.Builder("FieldBackArrow", iconSize, iconSize, ICON_VIEWPORT, ICON_VIEWPORT, autoMirror = true)
        .addPath(addPathNodes("M20,11H7.83l5.59,-5.59L12,4l-8,8l8,8l1.41,-1.41L7.83,13H20v-2z"), fill = SolidColor(Color.Black))
        .build()
}

/** Back arrow, title and one text action. The action goes below the title when large text leaves no room beside it. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun FieldTopBar(title: String, modifier: Modifier = Modifier, back: FieldTopBarBack? = null, trailingAction: FieldTopBarAction? = null) {
    FlowRow(
        modifier = modifier.fillMaxWidth().heightIn(min = FieldSpacing.topBarMinimumHeight),
        horizontalArrangement = Arrangement.SpaceBetween,
        itemVerticalAlignment = Alignment.CenterVertically,
    ) {
        // The arrow, not the empty rim of its touch target, lines up with the content below.
        val arrowInset = (FieldSpacing.minimumTouchTarget - iconSize) / 2
        Row(modifier = if (back != null) Modifier.offset(x = -arrowInset) else Modifier, verticalAlignment = Alignment.CenterVertically) {
            back?.let {
                IconButton(onClick = it.onBack, modifier = Modifier.size(FieldSpacing.minimumTouchTarget).testTag(it.testTag)) {
                    Icon(BackArrow, contentDescription = FIELD_BACK_SPOKEN_LABEL)
                }
            }
            Text(title, style = MaterialTheme.typography.headlineSmall, modifier = Modifier.semantics { heading() })
        }
        trailingAction?.let { FieldButton(it.label, FieldButtonRole.MINOR, it.onClick, Modifier.testTag(it.testTag)) }
    }
}

/**
 * Frame of every screen but Live: the bar stays while the content under it
 * scrolls, so Back is always in reach and small screens and large text fit.
 */
@Composable
fun FieldScreenScaffold(
    title: String,
    screenTestTag: String,
    modifier: Modifier = Modifier,
    back: FieldTopBarBack? = null,
    trailingAction: FieldTopBarAction? = null,
    content: @Composable ColumnScope.() -> Unit,
) {
    Surface(modifier = modifier.fillMaxSize().testTag(screenTestTag)) {
        Column(modifier = Modifier.fieldScreenInsetsPadding()) {
            FieldTopBar(title, back = back, trailingAction = trailingAction)
            Column(
                modifier = Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(top = FieldSpacing.small, bottom = FieldSpacing.large),
                verticalArrangement = Arrangement.spacedBy(FieldSpacing.sectionGap),
                content = content,
            )
        }
    }
}
