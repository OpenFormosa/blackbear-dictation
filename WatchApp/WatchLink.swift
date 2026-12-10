import Foundation
import WatchConnectivity

/// Queues finished dictations for iPhone with WatchConnectivity's background file transfer.
/// Audio and metadata stay in the outbox until the phone acknowledges that it saved the item;
/// a delivered-but-unsaved transfer is sent again on the next launch.
@MainActor
final class WatchLink: NSObject, ObservableObject {
    enum Delivery: Equatable { case idle, sending, saved, failed, noPhoneApp }

    static let limit = 30
    @Published private(set) var queued = 0
    @Published private(set) var delivery = Delivery.idle
    private let outbox: URL
    private let session: WCSession?

    init(folder: URL) {
        outbox = folder.appendingPathComponent("Outbox", isDirectory: true)
        session = WCSession.isSupported() ? WCSession.default : nil
        super.init()
        try? FileManager.default.createDirectory(at: outbox, withIntermediateDirectories: true)
        refresh()
        session?.delegate = self
        session?.activate()
    }

    var isFull: Bool { queued >= Self.limit }

    /// Moves the recording into the outbox (same volume, so the move is atomic) and starts a transfer.
    /// A dictation up to 10.5 s goes as a version 1 packet (the transcript in the metadata, which every iPhone build
    /// reads); a longer one as version 2, with the transcript inside the WAV (WatchWAV). Hashing a long recording
    /// takes a moment, so the file work runs off the main actor.
    func enqueue(audio: URL, transcript: FlashTranscript) async throws {
        let outbox = outbox
        try await Task.detached(priority: .userInitiated) {
            let packet = try Self.packet(audio: audio, transcript: transcript)
            let name = packet.id.uuidString
            let meta = outbox.appendingPathComponent(name + ".plist")
            let data = try PropertyListSerialization.data(fromPropertyList: packet.metadata, format: .binary, options: 0)
            try data.write(to: meta, options: .atomic)
            do { try FileManager.default.moveItem(at: audio, to: outbox.appendingPathComponent(name + ".wav")) }
            catch { try? FileManager.default.removeItem(at: meta); throw error }
        }.value
        refresh()
        sendPending()
    }

    /// The packet for a finished dictation. The phone ignores (and never acknowledges) one it cannot validate, so
    /// never queue such a packet: without segments the phone keeps the whole text as one cue.
    nonisolated private static func packet(audio: URL, transcript: FlashTranscript) throws -> WatchPacket {
        if transcript.duration <= WatchPacket.maxShortDuration {
            let digest = try WatchPacket.digest(audio)
            func make(_ segments: [WatchPacket.Segment]) -> WatchPacket {
                WatchPacket(duration: transcript.duration, text: String(transcript.text.prefix(WatchPacket.maxText)),
                            greedyText: String(transcript.greedyText.prefix(WatchPacket.maxText)),
                            decoder: transcript.decoder, segments: segments, audioSHA256: digest)
            }
            var packet = make(transcript.segments)
            if WatchPacket(metadata: packet.metadata) == nil { packet = make([]) }
            guard WatchPacket(metadata: packet.metadata) != nil else { throw FlashError.recording }
            return packet
        }
        func make(_ segments: [WatchPacket.Segment], sha: String) -> WatchPacket {
            WatchPacket(duration: transcript.duration, text: String(transcript.text.prefix(WatchPacket.maxLongText)),
                        greedyText: String(transcript.greedyText.prefix(WatchPacket.maxLongText)),
                        decoder: transcript.decoder, segments: segments, audioSHA256: sha, transcriptInAudio: true)
        }
        let placeholder = String(repeating: "0", count: 64)
        var draft = make(transcript.segments, sha: placeholder)
        if draft.with(draft.transcript) == nil { draft = make([], sha: placeholder) }
        guard draft.with(draft.transcript) != nil else { throw FlashError.recording }
        try WatchWAV.appendTranscript(draft.transcript, to: audio)
        let packet = make(draft.segments, sha: try WatchPacket.digest(audio))
        guard let header = WatchPacket(metadata: packet.metadata), header.with(packet.transcript) != nil else {
            throw FlashError.recording
        }
        return packet
    }

    /// Starts a transfer for every queued item that is not already in flight. Safe to call repeatedly.
    func sendPending() {
        guard queued > 0, let session, session.activationState == .activated else { return }
        guard session.isCompanionAppInstalled else { delivery = .noPhoneApp; return }
        let inFlight = Set(session.outstandingFileTransfers.compactMap { $0.file.metadata?["id"] as? String })
        for (id, wav, metadata) in items() where !inFlight.contains(id) {
            session.transferFile(wav, metadata: metadata)
        }
        delivery = .sending
    }

    private func items() -> [(String, URL, [String: Any])] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: outbox.path)) ?? []
        return names.filter { $0.hasSuffix(".plist") }.sorted().compactMap { name in
            let meta = outbox.appendingPathComponent(name)
            let wav = meta.deletingPathExtension().appendingPathExtension("wav")
            guard let data = try? Data(contentsOf: meta),
                  let dict = try? PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any],
                  let packet = WatchPacket(metadata: dict),
                  FileManager.default.fileExists(atPath: wav.path) else {
                // An orphan from an interrupted enqueue: nothing the phone could verify.
                try? FileManager.default.removeItem(at: meta)
                return nil
            }
            return (packet.id.uuidString, wav, dict)
        }
    }

    private func acknowledged(_ id: UUID) {
        for ext in ["wav", "plist"] {
            try? FileManager.default.removeItem(at: outbox.appendingPathComponent(id.uuidString + "." + ext))
        }
        refresh()
        delivery = queued == 0 ? .saved : .sending
    }

    private func failed() {
        delivery = .failed
    }

    private func refresh() {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: outbox.path)) ?? []
        queued = names.filter { $0.hasSuffix(".plist") }.count
        if queued == 0, delivery == .sending || delivery == .noPhoneApp { delivery = .idle }
    }
}

extension WatchLink: WCSessionDelegate {
    nonisolated func session(_ session: WCSession, activationDidCompleteWith state: WCSessionActivationState,
                             error: Error?) {
        Task { @MainActor in self.sendPending() }
    }

    nonisolated func session(_ session: WCSession, didFinish fileTransfer: WCSessionFileTransfer, error: Error?) {
        // Success only means delivered to iPhone; the outbox is cleared when the phone's acknowledgement arrives.
        guard error != nil else { return }
        Task { @MainActor in self.failed() }
    }

    nonisolated func session(_ session: WCSession, didReceiveUserInfo userInfo: [String: Any] = [:]) {
        guard let id = WatchPacket.ackID(userInfo) else { return }
        Task { @MainActor in self.acknowledged(id) }
    }

    nonisolated func session(_ session: WCSession, didReceiveMessage message: [String: Any]) {
        guard let id = WatchPacket.ackID(message) else { return }
        Task { @MainActor in self.acknowledged(id) }
    }

    nonisolated func sessionCompanionAppInstalledDidChange(_ session: WCSession) {
        Task { @MainActor in self.sendPending() }
    }
}
