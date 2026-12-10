import Foundation
import WatchConnectivity

/// Receives Apple Watch dictations. WatchConnectivity deletes a received file as soon as the delegate method
/// returns, so it is moved into a staging folder first; `Workspace.drainWatchInbox` then verifies, imports and
/// acknowledges it. The watch deletes its copy only after the acknowledgement arrives.
final class WatchInbox: NSObject, WCSessionDelegate {
    static let folder = URL.applicationSupportDirectory.appendingPathComponent("WatchInbox", isDirectory: true)

    struct Staged {
        let packet: WatchPacket
        let audio: URL
        let metadata: URL
    }

    private let session: WCSession?
    private let onStaged: @Sendable () -> Void

    init(onStaged: @escaping @Sendable () -> Void) {
        self.onStaged = onStaged
        session = WCSession.isSupported() ? WCSession.default : nil
        super.init()
        session?.delegate = self
        session?.activate()
    }

    /// False until the session is active; the item stays staged and is acknowledged on a later drain.
    func acknowledge(_ id: UUID) -> Bool {
        guard let session, session.activationState == .activated else { return false }
        session.transferUserInfo(WatchPacket.ack(id))
        return true
    }

    static func staged() -> [Staged] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        return names.filter { $0.hasSuffix(".plist") }.sorted().compactMap { name in
            let meta = folder.appendingPathComponent(name)
            let audio = meta.deletingPathExtension().appendingPathExtension("wav")
            guard FileManager.default.fileExists(atPath: audio.path), let data = try? Data(contentsOf: meta),
                  let dict = try? PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any],
                  let packet = WatchPacket(metadata: dict), name == packet.id.uuidString + ".plist" else { return nil }
            return Staged(packet: packet, audio: audio, metadata: meta)
        }
    }

    static func discard(_ item: Staged) {
        try? FileManager.default.removeItem(at: item.metadata)
        try? FileManager.default.removeItem(at: item.audio)
    }

    // MARK: WCSessionDelegate (called on a background queue)

    func session(_ session: WCSession, didReceive file: WCSessionFile) {
        guard let metadata = file.metadata, let packet = WatchPacket(metadata: metadata) else { return }
        let fm = FileManager.default
        try? fm.createDirectory(at: Self.folder, withIntermediateDirectories: true)
        var flags = URLResourceValues()
        flags.isExcludedFromBackup = true
        var folder = Self.folder
        try? folder.setResourceValues(flags)
        let base = Self.folder.appendingPathComponent(packet.id.uuidString)
        let audio = base.appendingPathExtension("wav"), meta = base.appendingPathExtension("plist")
        // A resend replaces a partial earlier copy; a complete staged copy is kept as is.
        if !(fm.fileExists(atPath: audio.path) && fm.fileExists(atPath: meta.path)) {
            try? fm.removeItem(at: audio)
            do {
                try fm.moveItem(at: file.fileURL, to: audio)
                let data = try PropertyListSerialization.data(fromPropertyList: metadata, format: .binary, options: 0)
                try data.write(to: meta, options: .atomic)
            } catch {
                try? fm.removeItem(at: audio)
                return
            }
        }
        onStaged()
    }

    func session(_ session: WCSession, activationDidCompleteWith state: WCSessionActivationState, error: Error?) {
        if state == .activated { onStaged() }
    }

    func sessionDidBecomeInactive(_ session: WCSession) {}

    func sessionDidDeactivate(_ session: WCSession) {
        // Switching to another paired watch: reactivate for the new one.
        session.activate()
    }
}
