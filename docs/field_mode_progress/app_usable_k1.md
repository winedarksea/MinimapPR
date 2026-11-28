# Field app usable — K1 Model store (Kotlin)

Branch `field-app-usable-k1`. Owns `field-app/shared/src/*/kotlin/com/minimappr/field/models/*` and their tests.

## What landed

commonMain `models/`
- `FieldModelFileState.kt` — `FieldModelFileSource { BUNDLED_ASSET, DOWNLOADED, EXTERNALLY_PUSHED }` (with `userDeletable`, true only for DOWNLOADED), `FieldModelFileIntegrity { SHA256_VERIFIED, UNPINNED_PRESENT }`, `FieldModelFileState = Missing | Downloading(bytesSoFar, totalBytes: Long?, waitingFor: String? = null) | Verifying | Ready(source, integrity) | Failed(reason)`.
- `FieldModelManifest.kt` — `FieldModelManifestFile(fileName, sizeBytes?, sha256Hex?, downloadUrl?)` (a downloadable file must be pinned; enforced in `init`), `FieldModelLicence(licenceName, attribution, distributionCaveat?)`, `FieldChainMemberModelManifest(memberId, displayName, files, licence)`.
- `FieldModelCatalog.kt` — the one manifest file. `FieldModelMemberIds` + BirdNET/YAMNet/drone-head manifests.
- `FieldChainMemberModelState.kt` — `FieldModelFileStatus(manifestFile, state, bytesUsedOnDevice, deletableBytes)`, `FieldChainMemberModelState(manifest, files)` with `state` (aggregate), `downloadAvailable`, `obtainable`, `bytesUsedOnDevice`, `deletableBytes`, `canDelete`; list extensions `totalBytesUsedOnDevice()`, `totalDeletableBytes()`; `FieldModelStateAggregation`.
- `FieldModelStore.kt` — the Appendix interface verbatim + `FieldResolvedModelFile(absolutePath, source, integrity, sizeBytes)`.
- `FieldModelDownloader.kt` — download seam (`enqueue/progress/cancel/release`), `FieldModelDownloadRequest(url, destinationAbsolutePath, title, allowOverMeteredNetwork)`, `FieldModelDownloadProgress = Waiting | Running | Succeeded | Failed | Unknown`.

jvmCommonMain `models/` (Android + host JVM, so it is JVM-testable)
- `FieldModelStoreLayout.kt` — `FieldModelStoreConfiguration` (poll interval, `.part` suffix, digest buffer, asset dir `models`, bookkeeping file names) and `FieldModelStoreDirectories`.
- `FieldModelVerificationCache.kt` — streamed SHA-256 + cache keyed by (path, length, mtime), persisted, so a 72 MB pushed/downloaded file is hashed once, and re-hashed after a fresh `adb push`.
- `FieldPendingModelDownloads.kt` — persisted downloader ids, so a DownloadManager transfer that outlived the process is re-attached.
- `FieldModelFileResolver.kt` — `FieldBundledModelAssets` seam + per-file resolution in order bundled asset → downloaded → externally pushed. First copy that verifies wins; a copy that exists but fails its pin is skipped (never used) and reported as `Failed` only if nothing else is ready. Bundled assets are extracted once to `<bundled>/<bundleVersionTag>/<member>/<file>` (ORT needs a path); stale APK extractions pruned.
- `FileBackedFieldModelStore.kt` — the `FieldModelStore` implementation. `start()` re-attaches pending downloads and publishes; `refresh()` re-resolves (e.g. after adb push).

androidMain `models/`
- `AndroidDownloadManagerModelDownloader.kt` — `DownloadManager` (HTTP-range resume, survives app death, `setAllowedOverMetered/Roaming(allowOverMeteredNetwork)`, visible notification).
- `AndroidAssetBundledModelAssets.kt` — `AssetManager`; tag = package `lastUpdateTime`.
- `AndroidFieldModelStoreFactory.createAndStart(context, allowDownloadOverMeteredNetwork: () -> Boolean, scope, …)`.

## Contract for integrators
- Member ids: **`birdnet`, `yamnet`, `drone_head`** — mirrored from the server routing schema (`minimappr/classifiers/routing.py` default members), not `birdnet_v3`. Only `FieldModelMemberIds` needs editing if M1 chose different ids.
- Storage locations on Android:
  - pushed: `getExternalFilesDir("models")/<fileName>` — unchanged from today (`push_birdnet_model.sh`, `FieldClassifierConfiguration.modelDirectoryName`). `BirdnetV3OnnxClassifier` is untouched and still reads there.
  - downloaded: `getExternalFilesDir("downloaded_models")/<memberId>/<fileName>` (`.part` beside it while downloading). External app-specific dir because `DownloadManager` cannot write to internal storage; same-dir partial makes the post-verify rename atomic.
  - bundled extraction: `filesDir/bundled_models/<tag>/<memberId>/<fileName>`, from APK asset `assets/models/<memberId>/<fileName>`.
  - bookkeeping: `filesDir/model_store/`.
- `resolvedFile(memberId, fileName)` may hash a file the first time it sees it — call off the main thread (classifier worker). Returns null unless verified (or present-and-unpinned for unpinned bundled files).
- `startDownload` downloads only files that are not already ready from any source; reads the metered flag at enqueue time. `cancelDownload` discards partials. `delete` removes downloaded copies + partials only; bundled/pushed copies stay (`canDelete` false when only those exist).
- Aggregate member state precedence: Failed > Downloading (summed bytes) > Verifying > Missing > Ready (model file's source, weakest integrity).
- "Not available on this phone" = `!member.obtainable` (no ready copy and no download URL — e.g. YAMNet in an APK built without the asset).

## Tests
- commonTest: `FieldModelStateAggregationTest` (7), `FieldModelCatalogTest` (3: BirdNET pins/URLs equal `scripts/fetch_birdnet_v3.py`, member ids, bundled members not downloadable).
- jvmTest: `FieldModelFileResolverTest` (8: source order, corrupt copy skipped, failure reasons, unpinned bundled extraction once, re-extract on new APK, cache survives restart and invalidates on mtime), `FileBackedFieldModelStoreTest` (10: Downloading→Verifying→Ready, metered flag, waiting reason, hash mismatch, downloader failure, cancel, already-ready not re-downloaded, delete only downloaded, re-attach after restart, lost download record).
- Runs (2026-11-28): `:shared:jvmTest :shared:testDebugUnitTest :androidApp:assembleDebug` BUILD SUCCESSFUL; 28 new model tests pass (commonTest ones also run under testDebugUnitTest), no failures in either suite.

## Deviations
- Manifest lists only the inference files for BirdNET (model + labels), matching what the push script delivers, so a pushed install reads as Ready. Licence text is carried in `FieldModelLicence` rather than downloading `MODEL_LICENSE.txt` / `ACCEPTABLE_USE.txt`; add them as manifest files later if About should show the full text (they would then need pushing too, or a "required for inference" flag).
- `Downloading` gained an optional third field `waitingFor` (defaulted) so Settings can say "waiting for Wi-Fi"; additive to the Appendix shape.
- Implementation lives in jvmCommonMain (not androidMain) so the whole store runs under jvmTest; only the DownloadManager/AssetManager adapters and factory are Android.

## Needed from other phases / integration
- **M2:** fill `YAMNET_*` / `DRONE_HEAD_*` size + SHA-256 placeholders (and confirm file names `yamnet.onnx`, `yamnet_class_map.csv`, `drone_head.onnx`) in `FieldModelCatalog.kt`; place assets at `androidApp/src/main/assets/models/<memberId>/<fileName>`.
- **M1:** confirm chain member ids equal `birdnet` / `yamnet` / `drone_head`.
- **Integration (Wave 3):** create the store once (e.g. in `FieldMainActivity` / an app-scoped holder) with `AndroidFieldModelStoreFactory.createAndStart(context, { settings.value.device.allowModelDownloadOnMeteredNetwork }, appScope)`; switch `BirdnetV3OnnxClassifier.forApplicationModelDirectory` to `resolvedFile(FieldModelMemberIds.BIRDNET, FieldModelCatalog.BIRDNET_MODEL_FILE_NAME / BIRDNET_LABELS_FILE_NAME)`; call `refresh()` when Settings opens (picks up adb pushes).
- **U1 (manifest):** no new permissions needed. `INTERNET` already declared; `DownloadManager` writing into the app's own external files dir needs no storage permission; notification visibility is `VISIBLE` (the hidden variant would need `DOWNLOAD_WITHOUT_NOTIFICATION`, not used).
- Readiness probe (`FieldReadinessProbe.kt`) still checks the pushed path directly; integration may switch it to the store.
