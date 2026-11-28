# R8 rules for the release build (androidApp/build.gradle.kts).
# Library consumer rules (Compose, coroutines, OkHttp, kotlin-reflect) are
# merged automatically; these cover what reaches our code by reflection,
# JNI or ServiceLoader and ships no rules of its own.
#
# Not obfuscated: this is a field test instrument, and readable stack traces
# from logcat matter more than the few hundred KB renaming would save.
# Shrinking and optimisation stay on.
-dontobfuscate

# --- JNA (UniFFI's FFI runtime) ---------------------------------------------
# libjnidispatch.so looks up JNA classes, fields and methods by name from C,
# and Structure reads its own fields reflectively.
-keep class com.sun.jna.** { *; }
-keepclassmembers class * extends com.sun.jna.** { public *; }
-dontwarn java.awt.**
-dontwarn com.sun.jna.**

# --- UniFFI generated bindings (com.minimappr.field.ffi) --------------------
# Library interfaces are bound by JNA reflection (method names = Rust symbol
# names), Structures by field name, Callbacks invoked from Rust through JNA.
-keep class com.minimappr.field.ffi.** { *; }
-keep interface com.minimappr.field.ffi.** { *; }

# --- ONNX Runtime ------------------------------------------------------------
# libonnxruntime4j_jni.so calls back into the Java API by class/field name.
-keep class ai.onnxruntime.** { *; }

# --- Ktor (LAN host server + joiner client) ---------------------------------
# Server config loaders are found via ServiceLoader (META-INF/services).
-keep class * implements io.ktor.server.config.ConfigLoader { <init>(); }
-keep class * implements io.ktor.client.HttpClientEngineContainer { <init>(); }
# Ktor's internals use atomicfu-style field updaters on volatile fields by name.
-keepclassmembers class io.ktor.** { volatile <fields>; }
-dontwarn io.ktor.**
# Optional server/JVM classes Ktor and Netty-era code reference but Android lacks.
-dontwarn java.lang.management.**
-dontwarn org.slf4j.**
-dontwarn javax.naming.**
-dontwarn reactor.blockhound.**

# --- kotlinx / our own code --------------------------------------------------
# atomicfu-transformed fields in our own classes are updated by field name.
-keepclassmembers class com.minimappr.field.** { volatile <fields>; }
-dontwarn kotlinx.coroutines.debug.**
