import java.util.Properties

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.compose.compiler)
}

// Release signing comes from field-app/keystore.properties (gitignored; keys:
// storeFile, storePassword, keyAlias, keyPassword; storeFile relative to
// field-app/). Without that file assembleRelease still builds, unsigned:
// sign it later with apksigner, or add the file.
val releaseKeystorePropertiesFile = rootProject.file("keystore.properties")
val releaseKeystoreProperties: Properties? = releaseKeystorePropertiesFile.takeIf { it.isFile }?.let { file ->
    Properties().apply { file.inputStream().use(::load) }
}

android {
    namespace = "com.minimappr.field.android"
    compileSdk = libs.versions.android.compileSdk.get().toInt()

    defaultConfig {
        applicationId = "com.minimappr.field"
        minSdk = libs.versions.android.minSdk.get().toInt()
        targetSdk = libs.versions.android.targetSdk.get().toInt()
        // CI stamps these from the shared Python/Android release tag
        // (.github/workflows/field-app.yml); local builds use the defaults.
        versionCode = providers.gradleProperty("fieldAppVersionCode").map(String::toInt).getOrElse(1)
        versionName = providers.gradleProperty("fieldAppVersionName").getOrElse("0.0.0-dev")
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        // Must match :shared (same property) so the APK carries the Rust library.
        ndk.abiFilters += providers.gradleProperty("fieldapp.android.abis")
            .getOrElse("arm64-v8a,x86_64").split(",").map(String::trim).filter(String::isNotEmpty)
    }

    signingConfigs {
        releaseKeystoreProperties?.let { properties ->
            create("release") {
                storeFile = rootProject.file(properties.getProperty("storeFile"))
                storePassword = properties.getProperty("storePassword")
                keyAlias = properties.getProperty("keyAlias")
                keyPassword = properties.getProperty("keyPassword")
            }
        }
    }
    buildTypes {
        release {
            // R8 shrink/optimize + resource shrinking. JNA/UniFFI/ONNX Runtime
            // reach Kotlin/Java by reflection and JNI: see proguard-rules.pro.
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = signingConfigs.findByName("release")
        }
    }
    // Bundled models (.onnx assets) stay stored, not deflated: ONNX Runtime
    // can then map them from the APK without an inflate copy.
    androidResources { noCompress += "onnx" }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlin {
        compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
    // ExportedComponentsTest reads the variant's merged manifest.
    testOptions.unitTests.isIncludeAndroidResources = true
    // The repo's tagged field-audio fixtures (48 kHz WAVs) as test-APK assets
    // for the on-device BirdNET test; never in the app APK.
    sourceSets.getByName("androidTest").assets.srcDir("../../tests/fixtures/field_audio")
    packaging {
        // Ktor/kotlinx/Netty jars ship licence, Maven and Kotlin-module
        // metadata that nothing reads at runtime on Android.
        resources {
            excludes += setOf(
                "/META-INF/{AL2.0,LGPL2.1}",
                "/META-INF/INDEX.LIST",
                "/META-INF/io.netty.versions.properties",
                "/META-INF/DEPENDENCIES",
                "/META-INF/LICENSE*",
                "/META-INF/NOTICE*",
                "/META-INF/*.kotlin_module",
                "/META-INF/versions/9/previous-compilation-data.bin",
                "/META-INF/maven/**",
                "/META-INF/native-image/**",
                "/META-INF/*.version",
                "DebugProbesKt.bin",
            )
        }
    }
}

dependencies {
    implementation(project(":shared"))
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.core.ktx)
    implementation(libs.kotlinx.coroutines.android)

    testImplementation(libs.junit)

    androidTestImplementation(libs.androidx.test.core)
    androidTestImplementation(libs.androidx.test.runner)
    androidTestImplementation(libs.androidx.test.rules)
    androidTestImplementation(libs.androidx.test.ext.junit)
    androidTestImplementation(libs.junit)
    androidTestImplementation(libs.androidx.compose.ui.test.junit4)
    androidTestImplementation(libs.androidx.test.espresso.core)
    debugImplementation(libs.androidx.compose.ui.test.manifest)
}
