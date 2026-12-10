import XCTest

/// Seeded random-input ("monkey") tests on the simulator UI fixtures, plus the Apple Watch draft flow and
/// scrolling/launch measurements. A monkey failure names its seed, so it replays exactly:
///   TEST_RUNNER_MONKEY_SEED=<seed> TEST_RUNNER_MONKEY_STEPS=<n> xcodebuild test … -only-testing:BlackBearUITests/MonkeyUITests
/// The monkey never starts the microphone or camera, never opens out-of-process pickers or share sheets and
/// never downloads: those would act on the host Mac or the network rather than on the app.
final class MonkeyUITests: XCTestCase {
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

    private struct Target {
        let type: XCUIElement.ElementType
        let identifier: String
        let label: String
        var name: String { identifier.isEmpty ? label : identifier }
        var kind: String {
            [.button: "button", .cell: "cell", .switch: "switch", .link: "link", .menuItem: "menu item", .slider: "slider",
             .textField: "text field", .searchField: "search field", .textView: "text view"][type] ?? "element"
        }
    }

    private static let deniedIdentifiers = ["capture.", "video.", "captions.open", "media.import", "live.", "camera",
                                            "transcript.export", "audioSearch."]
    private static let deniedLabels = ["錄音＋", "錄影", "麥克風", "相機", "下載", "匯入", "分享", "匯出", "模型包",
                                       "清除舊版模型", "Share", "Import", "Download"]
    private static let tappable: Set<XCUIElement.ElementType> = [.button, .cell, .switch, .link, .menuItem, .slider]
    private static let editable: Set<XCUIElement.ElementType> = [.textField, .searchField, .textView]

    override func setUpWithError() throws { continueAfterFailure = false }

    @MainActor
    private func launch(_ extra: [String: String] = [:]) -> XCUIApplication {
        let app = XCUIApplication()
        app.launchEnvironment["BLACKBEAR_UI_FIXTURE"] = "1"
        app.launchEnvironment["BLACKBEAR_UI_MIC_FIXTURE"] = "1"
        for (k, v) in extra { app.launchEnvironment[k] = v }
        app.launch()
        return app
    }

    private static func allowed(_ identifier: String, _ label: String) -> Bool {
        if deniedIdentifiers.contains(where: { identifier.hasPrefix($0) }) { return false }
        if deniedLabels.contains(where: { label.contains($0) }) { return false }
        return !(identifier.isEmpty && label.isEmpty)
    }

    /// One accessibility snapshot per step (querying every element separately is far slower).
    @MainActor
    private func targets(_ app: XCUIApplication) -> (tap: [Target], edit: [Target]) {
        guard let root = try? app.snapshot() else { return ([], []) }
        let screen = root.frame
        var tap: [Target] = [], edit: [Target] = []
        var stack: [XCUIElementSnapshot] = [root]
        while let s = stack.popLast() {
            stack.append(contentsOf: s.children)
            guard s.isEnabled, !s.frame.isEmpty, screen.intersects(s.frame),
                  Self.allowed(s.identifier, s.label) else { continue }
            let target = Target(type: s.elementType, identifier: s.identifier, label: s.label)
            if Self.tappable.contains(s.elementType) { tap.append(target) }
            else if Self.editable.contains(s.elementType) { edit.append(target) }
        }
        return (tap, edit)
    }

    @MainActor
    private func element(_ app: XCUIApplication, _ t: Target) -> XCUIElement {
        let all = app.descendants(matching: t.type)
        return t.identifier.isEmpty ? all.matching(NSPredicate(format: "label == %@", t.label)).firstMatch
                                    : all.matching(identifier: t.identifier).firstMatch
    }

    /// Dismisses system permission alerts that are not the app's own UI.
    @MainActor
    private func settle() {
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        guard springboard.alerts.firstMatch.exists else { return }
        for label in ["Don’t Allow", "不允許", "OK", "好"] where springboard.alerts.buttons[label].exists {
            springboard.alerts.buttons[label].tap()
            return
        }
    }

    @MainActor
    private func randomAction(_ app: XCUIApplication, _ rng: inout SplitMix) -> (String, () -> Void)? {
        let roll = Int.random(in: 0..<100, using: &rng)
        let found = targets(app)
        if roll < 62, let t = found.tap.randomElement(using: &rng) {
            let e = element(app, t)
            guard e.isHittable else { return nil }
            if t.type == .slider {
                let to = CGFloat.random(in: 0...1, using: &rng)
                return ("adjust slider '\(t.name)' to \(String(format: "%.2f", to))", { e.adjust(toNormalizedSliderPosition: to) })
            }
            return ("tap \(t.kind) '\(t.name)'", { e.tap() })
        }
        if roll < 72, let t = found.edit.randomElement(using: &rng) {
            let e = element(app, t)
            guard e.isHittable else { return nil }
            let text = ["鹿港", "OpenFormosa", "老街 OK", "臺北車站", "123", "滷肉飯"].randomElement(using: &rng)!
            return ("type '\(text)' into \(t.kind) '\(t.name)'", {
                e.tap()
                e.typeText(text)
            })
        }
        if roll < 80 {
            let back = app.navigationBars.buttons.element(boundBy: 0)
            if back.exists, back.isHittable, Self.allowed(back.identifier, back.label) {
                return ("navigate back '\(back.label)'", { back.tap() })
            }
        }
        if roll < 92 { return ("swipe up", { app.swipeUp() }) }
        return ("swipe down", { app.swipeDown() })
    }

    @MainActor
    func testMonkeyKeepsAppAliveAndResponsive() {
        let env = ProcessInfo.processInfo.environment
        let seed = UInt64(env["MONKEY_SEED"] ?? "") ?? 20_261_205
        let steps = Int(env["MONKEY_STEPS"] ?? "") ?? 300
        var rng = SplitMix(state: seed)
        let app = launch(["BLACKBEAR_UI_WATCH_FIXTURE": "correction", "BLACKBEAR_UI_LARGE_FIXTURE": "1"])
        XCTAssertTrue(app.wait(for: .runningForeground, timeout: 20))
        var log: [String] = [], slow: [String] = []
        var actions = 0
        for step in 0..<steps {
            settle()
            guard let (name, run) = randomAction(app, &rng) else { continue }
            let started = Date()
            run()
            actions += 1
            // XCUITest waits for the app to go idle after each event, so this is the time for the UI to settle.
            let seconds = Date().timeIntervalSince(started)
            log.append(String(format: "%03d %.2fs %@", step, seconds, name))
            if seconds > 3 { slow.append(log.last!) }
            guard app.state == .runningForeground else {
                attach(log, "monkey-log-seed-\(seed)")
                XCTFail("App left the foreground at step \(step) after \(name) (seed \(seed)).")
                return
            }
        }
        attach(log, "monkey-log-seed-\(seed)")
        let shot = XCTAttachment(screenshot: app.screenshot())
        shot.name = "monkey-final-seed-\(seed)"
        shot.lifetime = .keepAlways
        add(shot)
        print("MONKEY seed=\(seed) steps=\(steps) actions=\(actions) slow=\(slow.count)")
        XCTAssertGreaterThan(actions, steps / 2, "The monkey found too little to do (seed \(seed)).")
        XCTAssertLessThanOrEqual(slow.count, max(1, steps / 50),
                                 "UI was slow to settle (seed \(seed)):\n" + slow.joined(separator: "\n"))
    }

    @MainActor
    func testWatchDraftCorrectionPreviewAndApply() {
        let app = launch(["BLACKBEAR_UI_WATCH_FIXTURE": "correction"])
        let item = app.buttons.containing(.staticText, identifier: "Apple Watch 聽寫").firstMatch
        XCTAssertTrue(item.waitForExistence(timeout: 12))
        item.tap()
        // The preview computed by BlackBear-ASR is waiting; nothing is written before 採用修正.
        let apply = app.buttons["watch.correction.apply"]
        XCTAssertTrue(apply.waitForExistence(timeout: 6))
        XCTAssertTrue(app.staticTexts["BlackBear 建議修改 2 段。採用前請回聽核對。"].exists)
        XCTAssertTrue(app.staticTexts["巷口那家魯肉飯今天公休"].exists)
        XCTAssertTrue(app.staticTexts["巷口那家滷肉飯今天公休。"].exists)
        capture("watch-correction-preview", app)
        apply.tap()
        XCTAssertTrue(apply.waitForNonExistence(timeout: 5))
        let corrected = app.buttons.containing(.staticText, identifier: "巷口那家滷肉飯今天公休。").firstMatch
        for _ in 0..<4 where !corrected.exists { app.swipeUp() }
        XCTAssertTrue(corrected.waitForExistence(timeout: 4))
        XCTAssertFalse(app.staticTexts["巷口那家魯肉飯今天公休"].exists)
        let origin = app.descendants(matching: .any)["watch.origin"].firstMatch
        for _ in 0..<4 where !origin.exists { app.swipeDown() }
        XCTAssertTrue(origin.waitForExistence(timeout: 4))
        XCTAssertTrue(origin.label.contains("已用完整版 BlackBear 校正"), origin.label)
        capture("watch-correction-applied", app)
    }

    @MainActor
    func testWatchDraftKeepLeavesTranscriptUnchanged() {
        let app = launch(["BLACKBEAR_UI_WATCH_FIXTURE": "correction"])
        let item = app.buttons.containing(.staticText, identifier: "Apple Watch 聽寫").firstMatch
        XCTAssertTrue(item.waitForExistence(timeout: 12))
        item.tap()
        let keep = app.buttons["watch.correction.keep"]
        XCTAssertTrue(keep.waitForExistence(timeout: 6))
        keep.tap()
        XCTAssertTrue(keep.waitForNonExistence(timeout: 5))
        let draft = app.buttons.containing(.staticText, identifier: "巷口那家魯肉飯今天公休").firstMatch
        for _ in 0..<4 where !draft.exists { app.swipeUp() }
        XCTAssertTrue(draft.waitForExistence(timeout: 4))
        let origin = app.descendants(matching: .any)["watch.origin"].firstMatch
        for _ in 0..<4 where !origin.exists { app.swipeDown() }
        XCTAssertTrue(origin.label.contains("來自 Apple Watch 的草稿"), origin.label)
    }

    @MainActor
    func testLaunchTime() {
        let options = XCTMeasureOptions()
        options.iterationCount = 3
        measure(metrics: [XCTApplicationLaunchMetric(waitUntilResponsive: true)], options: options) {
            _ = launch(["BLACKBEAR_UI_LARGE_FIXTURE": "1", "BLACKBEAR_UI_WATCH_FIXTURE": "1"])
        }
    }

    @MainActor
    func testLargeLibraryAndLongTranscriptScrollSmoothly() {
        let app = launch(["BLACKBEAR_UI_LARGE_FIXTURE": "1"])
        XCTAssertTrue(app.buttons.containing(.staticText, identifier: "長篇壓力測試").firstMatch.waitForExistence(timeout: 20))
        let options = XCTMeasureOptions()
        options.iterationCount = 3
        measure(metrics: [XCTOSSignpostMetric.scrollingAndDecelerationMetric], options: options) {
            app.swipeUp(velocity: .fast)
            app.swipeUp(velocity: .fast)
            app.swipeDown(velocity: .fast)
            app.swipeDown(velocity: .fast)
        }
        let long = app.buttons.containing(.staticText, identifier: "長篇壓力測試").firstMatch
        for _ in 0..<6 where !long.isHittable { app.swipeDown(velocity: .fast) }
        let opened = Date()
        long.tap()
        let first = app.staticTexts.matching(NSPredicate(format: "label CONTAINS %@", "第 1 段：")).firstMatch
        XCTAssertTrue(first.waitForExistence(timeout: 10))
        let openSeconds = Date().timeIntervalSince(opened)
        let started = Date()
        for _ in 0..<8 { app.swipeUp(velocity: .fast) }
        let scrollSeconds = Date().timeIntervalSince(started)
        print(String(format: "LONG-TRANSCRIPT open=%.2fs scroll8=%.2fs", openSeconds, scrollSeconds))
        XCTAssertLessThan(openSeconds, 4, "opening an 800-cue transcript took too long")
        XCTAssertLessThan(scrollSeconds, 20, "scrolling an 800-cue transcript took too long")
        XCTAssertEqual(app.state, .runningForeground)
    }

    @MainActor
    private func capture(_ name: String, _ app: XCUIApplication) {
        let a = XCTAttachment(screenshot: app.screenshot())
        a.name = name
        a.lifetime = .keepAlways
        add(a)
    }

    private func attach(_ lines: [String], _ name: String) {
        let a = XCTAttachment(string: lines.joined(separator: "\n"))
        a.name = name
        a.lifetime = .keepAlways
        add(a)
    }
}
