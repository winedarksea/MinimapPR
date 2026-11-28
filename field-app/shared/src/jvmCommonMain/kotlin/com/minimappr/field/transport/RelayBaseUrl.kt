package com.minimappr.field.transport

private const val HTTP_SCHEME_PREFIX = "http://"
private const val HTTPS_SCHEME_PREFIX = "https://"
private const val WEB_SOCKET_SCHEME_PREFIX = "ws://"
private const val SECURE_WEB_SOCKET_SCHEME_PREFIX = "wss://"

/**
 * The relay Worker's origin, e.g. `http://192.168.1.30:8787` (local
 * wrangler) or `https://relay.example.org`. The FFI builds paths and
 * queries; this only joins them to the origin and swaps `http(s)` for
 * `ws(s)` on the WebSocket upgrade, as `relay_connect_path_and_query` asks.
 */
class RelayBaseUrl private constructor(private val originWithoutTrailingSlash: String) {
    fun httpUrl(path: String): String = originWithoutTrailingSlash + path

    fun webSocketUrl(pathAndQuery: String): String {
        val origin = when {
            originWithoutTrailingSlash.startsWith(HTTPS_SCHEME_PREFIX) ->
                SECURE_WEB_SOCKET_SCHEME_PREFIX + originWithoutTrailingSlash.removePrefix(HTTPS_SCHEME_PREFIX)
            else -> WEB_SOCKET_SCHEME_PREFIX + originWithoutTrailingSlash.removePrefix(HTTP_SCHEME_PREFIX)
        }
        return origin + pathAndQuery
    }

    override fun toString(): String = originWithoutTrailingSlash

    companion object {
        /** Null when the text is not an http(s) URL (a settings field may hold anything). */
        fun parseOrNull(text: String): RelayBaseUrl? {
            val trimmed = text.trim().trimEnd('/')
            val hasHttpScheme = trimmed.startsWith(HTTP_SCHEME_PREFIX) || trimmed.startsWith(HTTPS_SCHEME_PREFIX)
            val hasHost = trimmed.substringAfter("://").isNotEmpty()
            return if (hasHttpScheme && hasHost) RelayBaseUrl(trimmed) else null
        }

        fun parse(text: String): RelayBaseUrl =
            parseOrNull(text) ?: throw IllegalArgumentException("relay URL '$text' is not http(s)://host[:port]")
    }
}
