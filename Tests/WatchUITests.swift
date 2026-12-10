import XCTest

/// Apple Watch UI tests. The app's DEBUG simulator hook `BLACKBEAR_WATCH_UI_FIXTURE` makes "開始聽寫" use a prepared
/// 24 kHz mono clip instead of the microphone. Give a speech clip with
///   TEST_RUNNER_BLACKBEAR_WATCH_CLIP=<path.wav> [TEST_RUNNER_BLACKBEAR_WATCH_REF=<expected text>]
/// otherwise a quiet generated clip checks the no-speech path. TEST_RUNNER_BLACKBEAR_EXPECT_PHONE=1 also waits for
/// the paired iPhone simulator to acknowledge the transfer. Monkey replay: TEST_RUNNER_MONKEY_SEED / _STEPS.
final class WatchUITests: XCTestCase {
    private struct SplitMix: RandomNumberGenerator {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    private let env = ProcessInfo.processInfo.environment

    override func setUpWithError() throws { continueAfterFailure = false }

    /// The speech clip from the environment, or one second of quiet noise written as a 24 kHz mono WAV.
    private func clip() throws -> (url: URL, speech: Bool) {
        if let path = env["BLACKBEAR_WATCH_CLIP"], FileManager.default.fileExists(atPath: path) {
            return (URL(fileURLWithPath: path), true)
        }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("watch-quiet.wav")
        let samples = 24_000
        var rng = SplitMix(state: 7)
        var data = Data()
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        data.append(contentsOf: Array("RIFF".utf8)); u32(UInt32(36 + samples * 2))
        data.append(contentsOf: Array("WAVEfmt ".utf8)); u32(16); u16(1); u16(1); u32(24_000); u32(48_000); u16(2); u16(16)
        data.append(contentsOf: Array("data".utf8)); u32(UInt32(samples * 2))
        for _ in 0..<samples { u16(UInt16(bitPattern: Int16.random(in: -3...3, using: &rng))) }
        try data.write(to: url)
        return (url, false)
    }

    @MainActor
    private func launch(_ clip: URL) -> XCUIApplication {
        let app = XCUIApplication()
        app.launchEnvironment["BLACKBEAR_WATCH_UI_FIXTURE"] = clip.path
        app.launch()
        return app
    }

    @MainActor
    private func clearPrevious(_ app: XCUIApplication) {
        // A pending clip from an earlier run would replace the start button.
        let discard = app.buttons["watch.discard"]
        if discard.waitForExistence(timeout: 2) {
            discard.tap()
            app.buttons["刪除錄音"].firstMatch.tap()
        }
    }

    @MainActor
    func testDictationUsesCTCPlus3GramAndQueuesForPhone() throws {
        let (url, speech) = try clip()
        let app = launch(url)
        clearPrevious(app)
        let start = app.buttons["watch.start"]
        XCTAssertTrue(start.waitForExistence(timeout: 90), "the Flash model is not embedded in this build, or did not load")
        start.tap()
        let stop = app.buttons["watch.stop"]
        XCTAssertTrue(stop.waitForExistence(timeout: 5))
        stop.tap()
        let stopped = Date()
        if !speech {
            XCTAssertTrue(app.staticTexts["watch.noSpeech"].waitForExistence(timeout: 60))
            return
        }
        let transcript = app.staticTexts["watch.transcript"]
        XCTAssertTrue(transcript.waitForExistence(timeout: 60))
        let seconds = Date().timeIntervalSince(stopped)
        let text = transcript.label
        print(String(format: "WATCH-DICTATION %.2fs %@", seconds, text))
        XCTAssertFalse(text.isEmpty)
        // Proves the bundled token 3-gram LM ran (greedy CTC would be watch.decoder.ctc). Not shown to people.
        XCTAssertTrue(app.staticTexts["watch.decoder.ctc+3gram"].exists)
        if let ref = env["BLACKBEAR_WATCH_REF"], !ref.isEmpty {
            let cer = Double(Self.distance(Array(text), Array(ref))) / Double(ref.count)
            print(String(format: "WATCH-CER %.3f ref=%@", cer, ref))
            XCTAssertLessThanOrEqual(cer, 0.5, "\(text) vs \(ref)")
        }
        let link = app.descendants(matching: .any)["watch.link"].firstMatch
        XCTAssertTrue(link.waitForExistence(timeout: 10), "the dictation was not queued for iPhone")
        if env["BLACKBEAR_EXPECT_PHONE"] == "1" {
            let saved = NSPredicate(format: "label CONTAINS %@", "已存到 iPhone")
            XCTAssertEqual(XCTWaiter.wait(for: [XCTNSPredicateExpectation(predicate: saved, object: link)], timeout: 120),
                           .completed, link.label)
        }
        let shot = XCTAttachment(screenshot: app.screenshot())
        shot.name = "watch-dictation"
        shot.lifetime = .keepAlways
        add(shot)
    }

    @MainActor
    func testWatchMonkey() throws {
        let seed = UInt64(env["MONKEY_SEED"] ?? "") ?? 20_261_206
        let steps = Int(env["MONKEY_STEPS"] ?? "") ?? 150
        var rng = SplitMix(state: seed)
        let app = launch(try clip().url)
        XCTAssertTrue(app.wait(for: .runningForeground, timeout: 15))
        var log: [String] = [], slow: [String] = []
        for step in 0..<steps {
            let roll = Int.random(in: 0..<100, using: &rng)
            var name = "swipe up", run: () -> Void = { app.swipeUp() }
            if roll < 70 {
                let buttons = app.buttons.allElementsBoundByIndex.filter { $0.isHittable }
                if let b = buttons.randomElement(using: &rng) {
                    name = "tap '\(b.identifier.isEmpty ? b.label : b.identifier)'"
                    run = { b.tap() }
                }
            } else if roll < 85 {
                name = "swipe down"; run = { app.swipeDown() }
            }
            let started = Date()
            run()
            let seconds = Date().timeIntervalSince(started)
            log.append(String(format: "%03d %.2fs %@", step, seconds, name))
            if seconds > 8 { slow.append(log.last!) }
            guard app.state == .runningForeground else {
                attach(log, seed)
                XCTFail("Watch app left the foreground at step \(step) after \(name) (seed \(seed)).")
                return
            }
        }
        attach(log, seed)
        print("WATCH-MONKEY seed=\(seed) steps=\(steps) slow=\(slow.count)")
        XCTAssertLessThanOrEqual(slow.count, max(1, steps / 25), "slow steps (seed \(seed)):\n" + slow.joined(separator: "\n"))
    }

    private func attach(_ lines: [String], _ seed: UInt64) {
        let a = XCTAttachment(string: lines.joined(separator: "\n"))
        a.name = "watch-monkey-log-seed-\(seed)"
        a.lifetime = .keepAlways
        add(a)
    }

    private static func distance(_ a: [Character], _ b: [Character]) -> Int {
        var row = Array(0...b.count)
        for (i, x) in a.enumerated() {
            var previous = row[0]
            row[0] = i + 1
            for (j, y) in b.enumerated() {
                let current = row[j + 1]
                row[j + 1] = min(row[j + 1] + 1, row[j] + 1, previous + (x == y ? 0 : 1))
                previous = current
            }
        }
        return row[b.count]
    }
}
