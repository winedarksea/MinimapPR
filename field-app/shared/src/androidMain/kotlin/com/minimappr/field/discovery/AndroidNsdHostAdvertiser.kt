package com.minimappr.field.discovery

import android.content.Context
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.util.Log
import com.minimappr.field.FieldSessionConfiguration

private const val LOG_TAG = "FieldNsdAdvertiser"

/**
 * Wi-Fi host: advertises `_minimappr-field._tcp` with the [FieldNsdTxtRecord]
 * TXT keys. NSD may rename the service on a collision; the browser keys on
 * the TXT session id, not the name.
 *
 * Cloud relay sessions are never advertised: [register] needs the LAN
 * WebSocket server's bound port, which a relay host does not have, and the
 * TXT record has no transport field to say otherwise.
 *
 * Member count changes re-register (NSD has no in-place TXT update): the
 * old registration is withdrawn and the new one sent from
 * `onServiceUnregistered`, so the two never collide into a renamed service.
 */
class AndroidNsdHostAdvertiser(context: Context, private val configuration: FieldSessionConfiguration) {
    private val nsdManager = context.getSystemService(Context.NSD_SERVICE) as NsdManager
    private val lock = Any()
    private var registrationListener: NsdManager.RegistrationListener? = null
    private var requestedServiceName: String? = null
    private var listenPort: Int = 0
    private var advertisedRecord: FieldNsdTxtRecord? = null
    private var reregisterAfterUnregistration = false

    @Volatile var registeredServiceName: String? = null
        private set

    /** Idempotent while registered. `memberCount` includes the host. */
    fun register(
        serviceName: String,
        port: Int,
        hostNodeId: UInt,
        sessionIdHex: String,
        hostDisplayName: String? = null,
        appVersion: String? = null,
        memberCount: Int = 1,
        wireProtocolVersion: FieldWireProtocolVersion = localFieldWireProtocolVersion(),
    ): Unit = synchronized(lock) {
        if (advertisedRecord != null) return
        requestedServiceName = serviceName
        listenPort = port
        advertisedRecord = FieldNsdTxtRecord(
            txtSchemaVersion = configuration.nsdTxtProtocolVersion,
            hostNodeId = hostNodeId,
            sessionIdHex = sessionIdHex,
            hostDisplayName = hostDisplayName?.takeIf { it.isNotBlank() },
            wireProtocolVersion = wireProtocolVersion,
            appVersion = appVersion,
            memberCount = memberCount,
        )
        registerCurrentRecordLocked()
    }

    /** Re-advertises with the new count; a no-op when unchanged or not registered. */
    fun updateMemberCount(memberCount: Int): Unit = synchronized(lock) {
        val record = advertisedRecord ?: return
        if (record.memberCount == memberCount) return
        advertisedRecord = record.copy(memberCount = memberCount)
        val listener = registrationListener ?: return
        if (reregisterAfterUnregistration) return // the pending re-registration picks up the latest record
        reregisterAfterUnregistration = true
        try {
            nsdManager.unregisterService(listener)
        } catch (failure: IllegalArgumentException) {
            Log.w(LOG_TAG, "unregister for member count update failed: $failure")
            reregisterAfterUnregistration = false
        }
    }

    fun unregister(): Unit = synchronized(lock) {
        advertisedRecord = null
        reregisterAfterUnregistration = false
        val listener = registrationListener ?: return
        registrationListener = null
        runCatching { nsdManager.unregisterService(listener) }
        Unit
    }

    /** Caller holds [lock]. */
    private fun registerCurrentRecordLocked() {
        val record = advertisedRecord ?: return
        val serviceInfo = NsdServiceInfo().apply {
            serviceName = requestedServiceName
            serviceType = configuration.nsdServiceType
            port = listenPort
            record.toAttributes().forEach { (key, value) -> setAttribute(key, value) }
        }
        val listener = newRegistrationListener()
        registrationListener = listener
        nsdManager.registerService(serviceInfo, NsdManager.PROTOCOL_DNS_SD, listener)
    }

    private fun newRegistrationListener() = object : NsdManager.RegistrationListener {
        override fun onServiceRegistered(info: NsdServiceInfo) {
            registeredServiceName = info.serviceName
            Log.i(LOG_TAG, "registered ${info.serviceName} on port $listenPort")
        }

        override fun onRegistrationFailed(info: NsdServiceInfo, errorCode: Int) =
            Log.e(LOG_TAG, "NSD registration failed: $errorCode").let {}

        override fun onServiceUnregistered(info: NsdServiceInfo) {
            Log.i(LOG_TAG, "unregistered ${info.serviceName}")
            synchronized(lock) {
                if (!reregisterAfterUnregistration || registrationListener !== this) return
                reregisterAfterUnregistration = false
                registerCurrentRecordLocked()
            }
        }

        override fun onUnregistrationFailed(info: NsdServiceInfo, errorCode: Int) {
            Log.w(LOG_TAG, "NSD unregistration failed: $errorCode")
            synchronized(lock) { if (registrationListener === this) reregisterAfterUnregistration = false }
        }
    }
}
