package com.minimappr.field.ui.components

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import com.minimappr.field.ui.theme.FieldSpacing

/** Optional trailing text action of a [FieldSectionHeader] ("Download all", "Advanced"). */
data class FieldSectionHeaderAction(
    val label: String,
    val onClick: () -> Unit,
    val testTag: String = FieldComponentTestTags.SECTION_HEADER_ACTION,
)

/**
 * Section title for grouped content (Settings groups "This phone" / "Models",
 * Live "Other sounds"). Marked as a heading for TalkBack navigation.
 */
@Composable
fun FieldSectionHeader(
    title: String,
    modifier: Modifier = Modifier,
    supportingText: String? = null,
    action: FieldSectionHeaderAction? = null,
    testTag: String = FieldComponentTestTags.SECTION_HEADER,
) {
    Row(
        modifier = modifier
            .fillMaxWidth()
            .heightIn(min = FieldSpacing.minimumTouchTarget)
            .padding(top = FieldSpacing.small)
            .testTag(testTag),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(FieldSpacing.headingToDescription)) {
            Text(
                title,
                style = MaterialTheme.typography.titleSmall,
                color = MaterialTheme.colorScheme.primary,
                modifier = Modifier.semantics { heading() },
            )
            supportingText?.let {
                Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
        action?.let {
            FieldButton(it.label, FieldButtonRole.MINOR, it.onClick, Modifier.testTag(it.testTag))
        }
    }
}
