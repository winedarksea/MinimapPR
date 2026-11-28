# Field app usable — U1 Design system + packaging

Branch `field-app-usable-u1`. Plan row: U1 (Wave 1).

## What landed

### Compose theme (`shared/src/commonMain/kotlin/com/minimappr/field/ui/theme/`)
| File | Contents |
|---|---|
| `FieldColorSchemes.kt` | `FieldPaletteTones` (forest green / moss / sunrise amber / alarm red tonal ladders, paper + night-moss neutrals), `FieldLightColorScheme`, `FieldDarkColorScheme` (every M3 slot incl. surfaceContainer*) |
| `FieldStatusTones.kt` | `enum FieldStatusTone { OK, WARNING, PROBLEM, NEUTRAL }`, `FieldStatusToneColors(container, content, indicator)`, `FieldStatusPalette.colorsFor(tone)`, light + dark palettes |
| `FieldTypography.kt` | `FieldTypeScale` (sp tokens, one step up for outdoor glance reading), `FieldTypography`; system font (no bundled font) |
| `FieldShapesAndSpacing.kt` | `FieldCornerRadius`, `FieldShapes`, `FieldSpacing` (gutter, section gap, card padding, 48 dp touch target, choice-card min height, sync-dot / chip sizes, borders) |
| `FieldTheme.kt` | `@Composable FieldTheme(darkTheme = isSystemInDarkTheme()) { }`, `FieldTheme.statusPalette`, `Modifier.fieldScreenInsetsPadding()` (safe-drawing insets + gutter) |

Edge to edge: the theme consumes no insets; each screen applies `fieldScreenInsetsPadding()` (or Scaffold padding) so a full-bleed Live scene can run under the bars.

### Shared components (`shared/src/commonMain/kotlin/com/minimappr/field/ui/components/`)
All take `modifier` and a `testTag` (default = component-kind tag below; pass your own stable tag for specific instances).

| Composable | API summary | Default tag |
|---|---|---|
| `FieldCard(emphasis = STANDARD/HIGHLIGHTED, onClick?, enabled, content: ColumnScope)` | flat card, hairline border; HIGHLIGHTED = primary border + primaryContainer (species card selected in scene) | `field-card` |
| `FieldStatusChip(label, tone)` | tone pill with leading dot, not tappable | `field-status-chip` |
| `FieldSyncDot(tone, contentDescription)` | per-phone dot; description required (colour is not the only signal) | `field-sync-dot` |
| `FieldSectionHeader(title, supportingText?, action: FieldSectionHeaderAction?)` | heading semantics, primary title, optional trailing TextButton | `field-section-header` / `-action` |
| `FieldEmptyState(title, message, illustration?, action: FieldEmptyStateAction?)` | centered, explains next step | `field-empty-state` / `-action` |
| `FieldChoiceCard(title, explanation, onClick, enabled, leading?, supportingContent?)` | large one-tap card for Start (Join/Host/Solo) and Host (Wi-Fi/cellular, readiness in `supportingContent`) | `field-choice-card` |
| `FieldBanner(message, tone, action: FieldBannerAction?)` | the Start screen's single blocking banner | `field-banner` / `-action` |

Tone assertions without colour comparisons: `FieldComponentTestTags.toneMarkerTag(componentTag, tone)` -> `"<componentTag>-tone-ok"` is set on the tone dot inside chip / banner / sync dot. No icon library is a dependency of `shared`, so glyphs are slots.

### Android resources (`androidApp/src/main/res/`)
- Adaptive launcher icon `mipmap-anydpi/ic_launcher{,_round}.xml`: background `@color/field_launcher_background` (forest green), foreground `drawable/ic_launcher_foreground.xml` (three phones on a triangle around an amber sound source), monochrome `drawable/ic_launcher_monochrome.xml`. minSdk 31, so no raster fallbacks.
- Notification small icon `drawable/ic_stat_field_listening.xml` (white, same glyph cropped). Kept through resource shrinking by `raw/field_resource_keep.xml` until it is referenced.
- `values/themes.xml` + `values-night/themes.xml`: `Theme.MinimapprField` (platform Material NoActionBar parent; window background = Compose surface colour, transparent bars, no contrast scrims, light/dark bar icons, cutout shortEdges, Android 12+ `windowSplashScreenBackground` / `AnimatedIcon` / `IconBackgroundColor`). `values{,-night}/colors.xml` mirror the Compose palette so splash -> first frame has no flash.
- Manifest: `android:icon`, `android:roundIcon`, `android:theme="@style/Theme.MinimapprField"` only.

### Packaging (`androidApp/build.gradle.kts`, `androidApp/proguard-rules.pro`, `field-app/.gitignore`)
- `release`: `isMinifyEnabled = true`, `isShrinkResources = true`, `proguard-android-optimize.txt` + `proguard-rules.pro`.
- Keep rules: `com.sun.jna.**`, `com.minimappr.field.ffi.**` (classes + interfaces), `ai.onnxruntime.**`, Ktor ServiceLoader implementations (`ConfigLoader`, `HttpClientEngineContainer`), volatile fields in `io.ktor.**` and `com.minimappr.field.**`; `-dontwarn` for java.awt, JNA, Ktor, slf4j, javax.naming, management, blockhound, coroutines debug. R8 reported no missing classes.
- Signing: `field-app/keystore.properties` (storeFile relative to `field-app/`, storePassword, keyAlias, keyPassword). Absent -> `androidApp-release-unsigned.apk`. Verified both: with a throwaway keystore `apksigner verify` showed the signer; the files were deleted afterwards. `.gitignore`: `keystore.properties`, `*.jks`, `*.keystore` (confirmed ignored by `git status`).
- `androidResources { noCompress += "onnx" }`.
- Packaging excludes added: `META-INF/DEPENDENCIES`, top-level `LICENSE*`/`NOTICE*`, `*.kotlin_module`, `maven/**`, `native-image/**`, `*.version`, `previous-compilation-data.bin`, `DebugProbesKt.bin`. Licence attribution belongs on the About screen (U3).

## APK size report (arm64-v8a, release-profile Rust in both)
| | Baseline debug (before U1) | Debug (after U1) | **Release (R8, after U1)** |
|---|---:|---:|---:|
| APK total | 74,833,086 B (71.4 MiB) | 74,920,017 B | **42,964,277 B (41.0 MiB), -42.6 %** |
| dex | 36,264,908 (15 files) | 36,371,364 (16) | **4,772,728 (1)** |
| lib/libonnxruntime.so | 34,208,672 | 34,208,672 | 34,208,672 |
| lib/libminimappr_ffi.so | 3,369,968 | 3,369,968 | 3,369,968 |
| lib/libjnidispatch.so | 165,992 | 165,992 | 165,992 |
| lib/libonnxruntime4j_jni.so | 92,064 | 92,064 | 92,064 |
| lib/other (graphics.path, datastore) | 17,208 | 17,208 | 17,208 |
| resources.arsc | 425,832 | 427,516 | 91,376 |
| assets/ (OkHttp public suffix list, deflated) | 48,969 | 48,969 | 47,728 |
| META-INF/ (stored size) | 24,499 | 18,408 | 18,444 |
| res/ | 12,878 | 15,642 | 2,505 |

The plan's 76.6 MB baseline was measured with a different build; this worktree's step-0 debug APK is 74.8 MB. What's left is mostly ONNX Runtime (34 MB, 80 % of the release APK). A slimmed ORT build is out of scope for this batch; it's the next big saving. Native libs are stored uncompressed (page-aligned, the AGP default) in both builds.

## Tests run
- `:shared:jvmTest` — 70 tests, 0 failures (includes new `FieldColorContrastTest`, 4 tests: every text/fill pair the components use is at least 4.5:1 in light and dark, status indicators at least 3:1 against surface/card fills, distinct indicator per tone, tone-marker tag format).
- `:androidApp:assembleDebug` — OK.
- `:androidApp:assembleRelease` — OK **only with the `shared/build.gradle.kts` fix below** (unsigned, and signed with a throwaway keystore). `aapt2 dump` confirms the icon, monochrome, notification icon and theme survive resource shrinking, and the manifest points at them.
- R8 keep rules: verified on device only by the orchestrator (plan risk). Obfuscation is off, so a missing keep shows up as a readable `ClassNotFound` / `NoSuchMethod` in logcat.

## Deviations
- **`-dontobfuscate`**: shrinking + optimisation stay on, renaming is off. For a field test instrument readable logcat stack traces are worth more than the few hundred KB renaming saves, and it removes a whole class of reflection-by-name failures. Delete the line to turn renaming on.
- Components live in `ui/components/` (theme tokens in `ui/theme/`).
- Added `FieldBanner` (the Start screen's blocking banner) on top of the requested set.
- Splash uses the launcher foreground as its icon with the green icon background, not a separate 288 dp drawable.

## Needed from other phases / integration
1. **`shared/build.gradle.kts` (blocking for assembleRelease; not owned by U1).** With `fieldapp.rust.android.variant=release` (the gradle.properties default) the Debug cargo build uses the Release profile, so `cargoBuildAndroidArm64Debug` and `cargoBuildAndroidArm64Release` write the same `target/aarch64-linux-android/release/libminimappr_ffi.so`. Gradle's overlapping-output validation then fails `assembleRelease`. This was there before U1 (release had never been built) and has nothing to do with R8. Append this at the end of `shared/build.gradle.kts` (validated here: `:shared:jvmTest :androidApp:assembleDebug :androidApp:assembleRelease` green in one invocation, and assembleRelease alone):
   ```kotlin
   // With fieldapp.rust.android.variant=release the Debug cargo build uses the
   // Release profile, so the Debug and Release cargo tasks write the same .so.
   // Run every Release-variant cargo task after the Debug build and the
   // bindings generation that read that file, so Gradle's overlapping-output
   // validation passes (the bytes are identical either way).
   if (androidRustVariantName == "release") {
       val debugAndroidCargoBuilds = tasks.matching { it.name.startsWith("cargoBuildAndroid") && it.name.endsWith("Debug") }
       tasks.matching { it.name.startsWith("cargoBuildAndroid") && it.name.endsWith("Release") }.configureEach {
           mustRunAfter(
               debugAndroidCargoBuilds,
               tasks.matching { it.name == "buildUniffiBindings" },
               tasks.matching { it.name.startsWith("copyAndroid") && it.name.endsWith("Debug") },
           )
       }
       tasks.matching { it.name.startsWith("copyAndroid") && it.name.endsWith("Release") }.configureEach {
           mustRunAfter(debugAndroidCargoBuilds)
       }
   }
   ```
2. **U4 (`ui/FieldApp.kt`)**: replace the `MaterialTheme { ... }` wrapper at the root with `FieldTheme { ... }` (import `com.minimappr.field.ui.theme.FieldTheme`). Screens should use `Modifier.fieldScreenInsetsPadding()` instead of `safeDrawingPadding().padding(SCREEN_PADDING)`.
3. **I1 (`FieldMainActivity.kt`)**: once the UI follows the system dark mode, change `enableEdgeToEdge(statusBarStyle = SystemBarStyle.light(...), navigationBarStyle = SystemBarStyle.light(...))` to `SystemBarStyle.auto(Color.TRANSPARENT, Color.TRANSPARENT)` for both, or the dark theme gets dark bar icons on a dark background. The old comment about a "dark window theme" is stale: the window theme is now `Theme.MinimapprField` (light/dark per system).
4. **I1 / Wave 4 (`FieldCaptureNotification.kt:52`)**: `.setSmallIcon(android.R.drawable.ic_btn_speak_now)` -> `.setSmallIcon(R.drawable.ic_stat_field_listening)`. After that, `res/raw/field_resource_keep.xml` can be deleted.
5. **Debug-only behaviour in release**: if any debug broadcast or launch extra is gated on `BuildConfig.DEBUG`, it is off in the release APK. Expected, but the bench smoke test should use the debug APK for scripted runs.
6. **Licences (U3 About)**: top-level `META-INF/LICENSE*`/`NOTICE*` are excluded from the APK, so the About screen's licences/attribution list is where Apache-2.0 notices must appear.
