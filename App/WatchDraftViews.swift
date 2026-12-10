import SwiftUI

/// Shown on recordings that came from the Apple Watch: what the watch used, and the correction action.
struct WatchDraftSection: View {
    @EnvironmentObject private var w: Workspace
    let id: UUID
    let origin: WatchOrigin
    let hasCues: Bool

    var body: some View {
        Section {
            VStack(alignment: .leading, spacing: 6) {
                Label(origin.corrected ? "已用完整版 BlackBear 校正" : "來自 Apple Watch 的草稿", systemImage: "applewatch")
                    .font(.headline)
                Text(origin.corrected
                     ? "手錶的快速辨識已由 iPhone 上的完整版 BlackBear 逐段校正。"
                     : "這是手錶上的快速辨識，沒有標點，可能有錯字。")
                    .font(.footnote).foregroundStyle(.secondary)
                // Small print, for whoever checks which watch decoder ran (device acceptance).
                Text("手錶辨識：" + (origin.decoder == "ctc+3gram" ? "BlackBear Flash＋語言模型" : "BlackBear Flash"))
                    .font(.caption2).foregroundStyle(.secondary)
            }
            .padding(.vertical, 4)
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("watch.origin")
            #if canImport(MLX)
            if w.nativePackReady && hasCues {
                Button(origin.corrected ? "再用 BlackBear 校正一次" : "用 BlackBear 校正手錶草稿", systemImage: "wand.and.sparkles") {
                    w.correctWatchDraft(id)
                }
                .disabled(w.working != nil || w.activeCapture != nil || w.nativeInstalling)
                .accessibilityIdentifier("watch.correct")
            } else if !w.nativePackReady {
                Text("安裝 BlackBear 模型後，可用完整版逐段校正。").font(.footnote).foregroundStyle(.secondary)
            }
            #endif
        } header: {
            Text("Apple Watch")
        } footer: {
            Text("校正結果會先預覽，採用前不會改動逐字稿；採用後仍可還原上一版。")
        }
    }
}

/// Character-level differences between a draft and its correction.
enum CharacterChanges {
    /// `text` with the characters `other` lacks marked by `mark`. Added punctuation is left plain:
    /// every sentence gains "。" and marking it would hide the word fixes.
    static func marking(_ text: String, against other: String, _ mark: (inout AttributedString) -> Void) -> AttributedString {
        let characters = Array(text)
        var changed = Set<Int>()
        for change in characters.difference(from: Array(other)) {
            if case let .insert(offset, element, _) = change, !element.isPunctuation { changed.insert(offset) }
        }
        var result = AttributedString()
        var run = "", runChanged = false
        func flush() {
            guard !run.isEmpty else { return }
            var piece = AttributedString(run)
            if runChanged { mark(&piece) }
            result.append(piece)
            run = ""
        }
        for (i, character) in characters.enumerated() {
            if changed.contains(i) != runChanged { flush(); runChanged = changed.contains(i) }
            run.append(character)
        }
        flush()
        return result
    }
}

/// Side-by-side preview of the watch draft and BlackBear's correction, segment by segment.
struct WatchCorrectionSheet: View {
    @EnvironmentObject private var w: Workspace
    let correction: WatchCorrection

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Text(correction.changed == 0
                         ? "BlackBear 沒有建議修改。"
                         : "BlackBear 建議修改 \(correction.changed) 段。採用前請回聽核對。")
                        .font(.subheadline)
                }
                ForEach(correction.items) { item in
                    Section(Clock.range(item.start, item.end)) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("手錶草稿").font(.caption).foregroundStyle(.secondary)
                            // What BlackBear would replace, struck through (魯 in 魯肉飯).
                            Text(CharacterChanges.marking(item.before, against: item.after) {
                                $0.strikethroughStyle = Text.LineStyle.single
                            })
                            .foregroundStyle(.secondary)
                        }
                        VStack(alignment: .leading, spacing: 4) {
                            Text(item.before == item.after ? "BlackBear：不變" : "BlackBear 校正").font(.caption)
                                .foregroundStyle(item.before == item.after ? Color.secondary : BearPalette.action)
                            // What it writes instead, marked, so a one-character fix is not missed.
                            Text(CharacterChanges.marking(item.after, against: item.before) {
                                $0.inlinePresentationIntent = .stronglyEmphasized
                                $0.backgroundColor = BearPalette.action.opacity(0.18)
                            })
                        }
                        Button("回聽這段", systemImage: "play.circle") {
                            w.play(correction.id, at: item.start, rate: 1, until: item.end)
                        }
                    }
                }
            }
            .navigationTitle("校正預覽").navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("保留草稿") { w.watchCorrection = nil }.accessibilityIdentifier("watch.correction.keep")
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("採用修正") { w.applyWatchCorrection() }
                        .disabled(correction.changed == 0)
                        .accessibilityIdentifier("watch.correction.apply")
                }
            }
        }
    }
}
