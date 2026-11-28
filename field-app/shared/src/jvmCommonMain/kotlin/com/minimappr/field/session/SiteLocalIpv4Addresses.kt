package com.minimappr.field.session

import java.net.Inet4Address
import java.net.NetworkInterface
import java.net.SocketException

/**
 * Site-local IPv4 on any up, non-loopback interface: covers a Wi-Fi client
 * and this phone's own hotspot (where the active network is cellular but the
 * other phone joins our AP address). Empty when the interface list cannot be
 * read (no network permission or no interfaces yet).
 */
fun siteLocalIpv4Addresses(): List<String> = try {
    NetworkInterface.getNetworkInterfaces().toList()
        .filter { it.isUp && !it.isLoopback }
        .flatMap { networkInterface -> networkInterface.inetAddresses.toList() }
        .filterIsInstance<Inet4Address>()
        .filter { it.isSiteLocalAddress }
        .mapNotNull { it.hostAddress }
        .distinct()
} catch (unreadable: SocketException) {
    emptyList()
}

/** `ip:port` strings a joiner can type when NSD is blocked. */
fun lanJoinAddresses(listenPort: Int): List<String> = siteLocalIpv4Addresses().map { "$it:$listenPort" }
