package com.minimappr.field.ui.components

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.minimappr.field.ui.theme.FieldSpacing
import com.minimappr.field.ui.theme.fieldScreenInsetsPadding

/** [onBack] does what the system's Back does on the same screen. */
data class FieldTopBarBack(val onBack: () -> Unit, val testTag: String)

/** An icon at the end of the bar (the gear that opens Settings). */
data class FieldTopBarAction(val icon: ImageVector, val spokenLabel: String, val onClick: () -> Unit, val testTag: String)

/** The only word for it, spoken; on screen it is an arrow. */
const val FIELD_BACK_SPOKEN_LABEL = "Back"

/** Back arrow, title and one icon, in the same places at every text size: the title wraps between them. */
@Composable
fun FieldTopBar(title: String, modifier: Modifier = Modifier, back: FieldTopBarBack? = null, trailingAction: FieldTopBarAction? = null) {
    Row(modifier = modifier.fillMaxWidth().heightIn(min = FieldSpacing.topBarMinimumHeight), verticalAlignment = Alignment.CenterVertically) {
        back?.let {
            FieldIconButton(FieldIcons.BackArrow, FIELD_BACK_SPOKEN_LABEL, it.onBack, Modifier.offset(x = -fieldIconButtonInset), it.testTag)
        }
        FieldWholeWordText(
            title,
            style = MaterialTheme.typography.headlineSmall,
            modifier = Modifier.weight(1f).offset(x = if (back != null) -fieldIconButtonInset else 0.dp),
            textModifier = Modifier.semantics { heading() },
        )
        trailingAction?.let { FieldIconButton(it.icon, it.spokenLabel, it.onClick, Modifier.offset(x = fieldIconButtonInset), it.testTag) }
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
