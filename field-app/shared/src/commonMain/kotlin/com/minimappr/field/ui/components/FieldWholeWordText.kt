package com.minimappr.field.ui.components

import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.rememberTextMeasurer

private const val SHRINK_STEP = 0.95f
private const val SMALLEST_SCALE = 0.5f

/**
 * For titles and other short text beside buttons. It wraps between words;
 * where large text makes one word wider than the room left for it, the text
 * shrinks until the word fits instead of being broken inside.
 */
@Composable
fun FieldWholeWordText(text: String, style: TextStyle, modifier: Modifier = Modifier, textModifier: Modifier = Modifier) {
    val measurer = rememberTextMeasurer()
    BoxWithConstraints(modifier, contentAlignment = Alignment.CenterStart) {
        val fittingStyle = remember(text, style, constraints.maxWidth, measurer) { style.shrunkToFit(text, constraints.maxWidth, measurer) }
        Text(text, style = fittingStyle, modifier = textModifier)
    }
}

/** In steps, because Android's font scaling is not linear for large sizes. */
private fun TextStyle.shrunkToFit(text: String, maximumWidthPx: Int, measurer: TextMeasurer): TextStyle =
    generateSequence(1f) { it * SHRINK_STEP }
        .takeWhile { it >= SMALLEST_SCALE }
        .map { copy(fontSize = fontSize * it, lineHeight = lineHeight * it) }
        .run { firstOrNull { measurer.measure(text, it).multiParagraph.intrinsics.minIntrinsicWidth <= maximumWidthPx } ?: last() }
