package com.minimappr.field.classify

import com.minimappr.field.ffi.FieldSessionLabelName
import com.minimappr.field.ffi.FieldSessionPicture
import com.minimappr.field.node.FieldServiceStatus
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.filterNotNull
import kotlinx.coroutines.launch

/**
 * A phone names a label only when it has that model's label file. The host
 * logs the name of each label the first time it appears in a call
 * (`FieldSessionPicture.labelNames`, event-log kind 37), so this lookup
 * answers from this phone's own files first and the host's names after.
 */
class FieldHostLoggedLabelNameLookup(
    private val ownNames: FieldSpeciesNameLookup,
    hostLoggedNames: List<FieldSessionLabelName>,
) : FieldSpeciesNameLookup {
    private val hostLoggedLabelsById: Map<Int, BirdnetV3Label> = hostLoggedNames.associate { name ->
        name.labelId.toInt() to BirdnetV3Label(
            birdnetId = HOST_LOGGED_LABEL_ID_PREFIX + name.labelId,
            scientificName = name.scientificName,
            commonName = name.commonName,
            taxonGroup = name.group,
        )
    }

    override fun labelFor(labelId: Int): BirdnetV3Label? = ownNames.labelFor(labelId) ?: hostLoggedLabelsById[labelId]

    private companion object {
        const val HOST_LOGGED_LABEL_ID_PREFIX = "host-logged:"
    }
}

fun FieldSpeciesNameLookup.withHostLoggedNames(hostLoggedNames: List<FieldSessionLabelName>): FieldSpeciesNameLookup =
    if (hostLoggedNames.isEmpty()) this else FieldHostLoggedLabelNameLookup(this, hostLoggedNames)

/** What Live and the notification name labels with: this phone's files, then the host's logged names. */
fun FieldServiceStatus.sessionSpeciesNames(): FieldSpeciesNameLookup =
    speciesNames.withHostLoggedNames(session?.picture?.labelNames.orEmpty())

/**
 * Host: names this phone can give for labels in the picture's calls that
 * the session has not named yet (nor were offered before). Each call's
 * headline and every model family's best label count.
 */
fun FieldSessionPicture.labelNamesToLog(ownNames: FieldSpeciesNameLookup, alreadyOfferedLabelIds: Set<UInt>): List<FieldSessionLabelName> {
    val namedLabelIds = labelNames.mapTo(HashSet()) { it.labelId } + alreadyOfferedLabelIds
    return calls
        .flatMap { call -> listOfNotNull(call.labelId) + call.bestLabelPerModelFamily.map { it.labelId } }
        .distinct()
        .filter { it !in namedLabelIds }
        .mapNotNull { labelId ->
            // A blank name is no name: the core refuses it, and the label stays a number.
            ownNames.labelFor(labelId.toInt())?.takeIf { it.commonName.isNotBlank() }
                ?.let { label -> FieldSessionLabelName(labelId, label.commonName, label.scientificName, label.taxonGroup) }
        }
}

/**
 * Host side of the label-name log: feed it every picture; it logs each
 * label at most once per run through [logNames]
 * (`FieldMeshDevice.logSessionLabelNames`). A label this phone cannot name
 * is retried on later pictures, so names loaded late still get logged.
 */
class FieldHostLabelNameLogger(private val logNames: (List<FieldSessionLabelName>) -> Unit) {
    private val offeredLabelIds = mutableSetOf<UInt>()

    fun onPicture(picture: FieldSessionPicture, ownNames: FieldSpeciesNameLookup) {
        val names = picture.labelNamesToLog(ownNames, offeredLabelIds)
        if (names.isEmpty()) return
        logNames(names)
        names.mapTo(offeredLabelIds) { it.labelId }
    }
}

/** Host: runs a [FieldHostLabelNameLogger] over every picture and the latest own names. */
fun CoroutineScope.launchHostLabelNameLogging(
    pictures: Flow<FieldSessionPicture?>,
    ownNames: Flow<FieldSpeciesNameLookup>,
    logNames: (List<FieldSessionLabelName>) -> Unit,
): Job = launch {
    val logger = FieldHostLabelNameLogger(logNames)
    combine(pictures.filterNotNull(), ownNames) { picture, names -> picture to names }
        .collect { (picture, names) -> logger.onPicture(picture, names) }
}
