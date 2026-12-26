package com.minimappr.field.ui.start

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import com.minimappr.field.ui.theme.FieldSpacing
import com.minimappr.field.ui.theme.fieldScreenInsetsPadding

/** An on-screen back button (Android back does the same through the platform handler). */
data class StartFlowBackButton(val onBack: () -> Unit, val testTag: String)

/** A top-bar text action ("Settings"). */
data class StartFlowTopBarAction(val label: String, val onClick: () -> Unit, val testTag: String)

/**
 * Common frame of the Start-flow screens: surface, safe-drawing insets +
 * gutter, a top bar (optional back, title, optional trailing action) and a
 * scrolling column, so small screens (720p A03s) and large font scales fit.
 * The top bar wraps instead of breaking the title inside a word.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun StartFlowScaffold(
    title: String,
    screenTestTag: String,
    modifier: Modifier = Modifier,
    backButton: StartFlowBackButton? = null,
    trailingAction: StartFlowTopBarAction? = null,
    content: @Composable ColumnScope.() -> Unit,
) {
    Surface(modifier = modifier.fillMaxSize().testTag(screenTestTag)) {
        Column(
            modifier = Modifier.fieldScreenInsetsPadding().verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(FieldSpacing.sectionGap),
        ) {
            FlowRow(
                modifier = Modifier.fillMaxWidth().heightIn(min = FieldSpacing.minimumTouchTarget),
                horizontalArrangement = Arrangement.SpaceBetween,
                itemVerticalAlignment = Alignment.CenterVertically,
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    backButton?.let {
                        TextButton(
                            onClick = it.onBack,
                            modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(it.testTag),
                        ) { Text(StartFlowCommonText.BACK) }
                    }
                    Text(
                        title,
                        style = MaterialTheme.typography.headlineSmall,
                        modifier = Modifier.semantics { heading() },
                    )
                }
                trailingAction?.let {
                    TextButton(
                        onClick = it.onClick,
                        modifier = Modifier.heightIn(min = FieldSpacing.minimumTouchTarget).testTag(it.testTag),
                    ) { Text(it.label) }
                }
            }
            content()
        }
    }
}
