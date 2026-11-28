package com.minimappr.field.android

import android.content.Context
import android.net.ConnectivityManager
import android.net.LinkProperties
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import com.minimappr.field.session.entry.FieldNetworkPreflightConfiguration
import com.minimappr.field.session.entry.FieldNetworkSnapshot
import com.minimappr.field.session.entry.HostingReadinessByChoice
import com.minimappr.field.session.entry.RelayHealthCheckOutcome
import com.minimappr.field.session.entry.RelayHealthState
import com.minimappr.field.session.entry.reduceHostingReadiness
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.emitAll
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import java.net.Inet4Address
import java.net.NetworkInterface
import java.util.concurrent.ConcurrentHashMap

/**
 * Host-card pre-flight, driven by ConnectivityManager callbacks (no polling
 * of `activeNetwork`, which hides a local-only Wi-Fi behind cellular).
 *
 * - Wi-Fi hosting: any Wi-Fi network, internet or not, or this phone's own
 *   hotspot / tether. The AP is not a ConnectivityManager Network, so it is
 *   found as a private IPv4 interface no known network owns (cellular and
 *   VPN interfaces are owned, so their 10.x addresses never count), and the
 *   interface list is rescanned on a timer because hotspot toggles fire no
 *   callback.
 * - Cellular hosting: a validated internet network (cellular or Wi-Fi) plus
 *   one successful relay health check. [relayHealthCheck] is pluggable so
 *   the relay HTTP client stays with the relay link.
 */
class FieldNetworkPreflightProbe(
    context: Context,
    private val configuration: FieldNetworkPreflightConfiguration,
    private val relayHealthCheck: suspend (relayUrl: String) -> RelayHealthCheckOutcome,
) {
    private val connectivityManager = context.getSystemService(ConnectivityManager::class.java)

    /** Both Host cards; `relayUrls` is the effective relay URL (settings or build default), null = none configured. */
    fun hostingReadiness(relayUrls: Flow<String?>): Flow<HostingReadinessByChoice> = flow {
        coroutineScope {
            val snapshots = networkSnapshots().stateIn(this)
            val relayHealth = relayHealthStates(snapshots, relayUrls)
            emitAll(combine(snapshots, relayHealth, ::reduceHostingReadiness).distinctUntilChanged())
        }
    }

    /** Live network facts; emits immediately, then on every callback or interface rescan that changes them. */
    fun networkSnapshots(): Flow<FieldNetworkSnapshot> = callbackFlow {
        val networks = ConcurrentHashMap<Network, TrackedNetwork>()
        fun publish() = trySend(snapshotOf(networks.values.toList())).let {}
        val callback = object : ConnectivityManager.NetworkCallback() {
            override fun onCapabilitiesChanged(network: Network, capabilities: NetworkCapabilities) {
                networks.compute(network) { _, tracked -> (tracked ?: TrackedNetwork()).copy(capabilities = capabilities) }
                publish()
            }

            override fun onLinkPropertiesChanged(network: Network, linkProperties: LinkProperties) {
                networks.compute(network) { _, tracked -> (tracked ?: TrackedNetwork()).copy(linkProperties = linkProperties) }
                publish()
            }

            override fun onLost(network: Network) {
                networks.remove(network)
                publish()
            }
        }
        connectivityManager.registerNetworkCallback(everyNetworkRequest(), callback)
        publish()
        val rescanJob = launch {
            while (true) {
                delay(configuration.localInterfaceRescanIntervalMilliseconds)
                publish()
            }
        }
        awaitClose {
            rescanJob.cancel()
            runCatching { connectivityManager.unregisterNetworkCallback(callback) }
        }
    }.flowOn(Dispatchers.IO).distinctUntilChanged()

    @OptIn(ExperimentalCoroutinesApi::class)
    private fun relayHealthStates(snapshots: Flow<FieldNetworkSnapshot>, relayUrls: Flow<String?>): Flow<RelayHealthState> =
        combine(relayUrls, snapshots) { relayUrl, snapshot -> relayUrl to snapshot.hasValidatedInternet }
            .distinctUntilChanged()
            .flatMapLatest { (relayUrl, hasValidatedInternet) ->
                when {
                    relayUrl == null -> flowOf(RelayHealthState.NotConfigured)
                    // The reducer reports "no internet" first; a check now would only time out.
                    !hasValidatedInternet -> flowOf(RelayHealthState.Checking)
                    else -> periodicRelayHealthChecks(relayUrl)
                }
            }

    /** `Checking` once, then each outcome; a re-check keeps showing the last outcome until the new one lands. */
    private fun periodicRelayHealthChecks(relayUrl: String): Flow<RelayHealthState> = flow {
        emit(RelayHealthState.Checking)
        while (true) {
            val outcome = checkRelayOnce(relayUrl)
            emit(RelayHealthState.Checked(outcome))
            delay(
                if (outcome is RelayHealthCheckOutcome.Healthy) configuration.relayHealthRecheckIntervalMilliseconds
                else configuration.relayHealthRetryAfterFailureMilliseconds
            )
        }
    }

    private suspend fun checkRelayOnce(relayUrl: String): RelayHealthCheckOutcome = try {
        withTimeoutOrNull(configuration.relayHealthCheckTimeoutMilliseconds) { relayHealthCheck(relayUrl) }
            ?: RelayHealthCheckOutcome.Unreachable("no answer within ${configuration.relayHealthCheckTimeoutMilliseconds} ms")
    } catch (cancellation: CancellationException) {
        throw cancellation
    } catch (failure: Exception) {
        RelayHealthCheckOutcome.Unreachable(failure.message ?: failure::class.simpleName.orEmpty())
    }

    private data class TrackedNetwork(val capabilities: NetworkCapabilities? = null, val linkProperties: LinkProperties? = null)

    private fun snapshotOf(networks: List<TrackedNetwork>): FieldNetworkSnapshot {
        val wifiNetworks = networks.filter { it.capabilities?.isNonVpnWifi() == true }
        val wifiInterfaceNames = wifiNetworks.mapNotNull { it.linkProperties?.interfaceName }.toSet()
        val ownedInterfaceNames = networks.mapNotNull { it.linkProperties?.interfaceName }.toSet()
        val privateIpv4ByInterface = privateIpv4AddressesByInterfaceName()
        val tetheringInterfaceNames = privateIpv4ByInterface.keys - ownedInterfaceNames
        return FieldNetworkSnapshot(
            hasWifiNetwork = wifiNetworks.isNotEmpty(),
            hasLocalTetheringInterface = tetheringInterfaceNames.isNotEmpty(),
            hasValidatedInternet = networks.any { it.capabilities?.hasValidatedInternet() == true },
            localNetworkIpv4Addresses = (wifiInterfaceNames + tetheringInterfaceNames)
                .flatMap { privateIpv4ByInterface[it].orEmpty() }
                .distinct()
                .sorted(),
        )
    }

    private fun NetworkCapabilities.isNonVpnWifi() =
        hasTransport(NetworkCapabilities.TRANSPORT_WIFI) && !hasTransport(NetworkCapabilities.TRANSPORT_VPN)

    private fun NetworkCapabilities.hasValidatedInternet() =
        hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) && hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)

    /** Site-local IPv4 on up, non-loopback interfaces. An enumeration failure is reported as no interfaces (nothing to host on). */
    private fun privateIpv4AddressesByInterfaceName(): Map<String, List<String>> = runCatching {
        NetworkInterface.getNetworkInterfaces().toList()
            .filter { it.isUp && !it.isLoopback }
            .associate { networkInterface ->
                networkInterface.name to networkInterface.inetAddresses.toList()
                    .filterIsInstance<Inet4Address>()
                    .filter { it.isSiteLocalAddress }
                    .mapNotNull { it.hostAddress }
            }
            .filterValues { it.isNotEmpty() }
    }.getOrDefault(emptyMap())

    /**
     * The default request requires INTERNET and NOT_VPN; drop both so a
     * local-only Wi-Fi (hotspot without uplink) is seen and VPN interfaces
     * are known (owned) rather than mistaken for a tether.
     */
    private fun everyNetworkRequest(): NetworkRequest = NetworkRequest.Builder()
        .removeCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
        .removeCapability(NetworkCapabilities.NET_CAPABILITY_NOT_VPN)
        .build()
}
