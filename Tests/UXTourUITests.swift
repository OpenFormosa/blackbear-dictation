import XCTest

/// A screenshot tour of the screens a first-time user meets, run like a person would: open, look, cancel.
/// Skipped unless the runner gets BLACKBEAR_UX_TOUR_DIR (xcodebuild: TEST_RUNNER_BLACKBEAR_UX_TOUR_DIR=/path).
/// Each stop writes <tour><nn>-<name>.png, and an accessibility dump (.txt) where labels matter.
final class UXTourUITests: XCTestCase {
    private var dir: URL!
    private var step = 0
    private var tour = ""

    override func setUpWithError() throws {
        guard let path = ProcessInfo.processInfo.environment["BLACKBEAR_UX_TOUR_DIR"], !path.isEmpty else {
            throw XCTSkip("Set TEST_RUNNER_BLACKBEAR_UX_TOUR_DIR to run the screenshot tour.")
        }
        dir = URL(fileURLWithPath: path, isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        continueAfterFailure = true
    }

    override func tearDown() {
        XCUIDevice.shared.appearance = .light
        XCUIDevice.shared.orientation = .portrait
        super.tearDown()
    }

    // MARK: Tours

    @MainActor
    func testA_FirstRun() {
        tour = "A"
        let app = launch()
        wait(app.buttons["captions.open"], 20)
        snap("home-empty", app, tree: true)

        tap(app.buttons["引擎與隱私"], "privacy button")
        snap("engine-privacy", app, tree: true)
        app.swipeUp()
        snap("engine-privacy-bottom", app)
        if tap(app.buttons["隱私權政策與資料管理"], "policy link") {
            snap("policy", app, tree: true)
            back(app)
        }
        tap(app.buttons["完成"], "privacy done")

        tap(app.buttons["篩選錄音"], "library filter")
        snap("filter-menu", app)
        dismissPopover(app)

        tap(app.buttons["captions.open"], "live dictation card")
        snap("live-setup", app, tree: true)
        app.swipeUp()
        snap("live-setup-bottom", app)
        tap(app.buttons["取消"], "cancel live setup")

        tap(app.buttons["video.open"], "video card")
        snap("video-setup", app, tree: true)
        tap(app.buttons["取消"], "cancel video setup")

        tap(app.buttons["capture.primary"], "record dock button")
        snap("plain-setup", app, tree: true)
        tap(app.buttons["取消"], "cancel plain setup")

        tap(app.buttons["media.import"], "import card")
        sleep(3)
        snap("import-picker", app, tree: true)
        cancelSystemSheet(app, "import picker")

        let search = app.searchFields.firstMatch
        if tap(search, "home search") {
            sleep(1)
            snap("search-focused", app)
            search.typeText("老街")
            sleep(1)
            snap("search-no-results", app, tree: true)
        }
    }

    @MainActor
    func testB_RecordingWorkspace() {
        tour = "B"
        let app = launch(["BLACKBEAR_UI_FIXTURE": "1"])
        let sample = app.buttons.containing(.staticText, identifier: "地方訪談：鐵道與老街").firstMatch
        wait(sample, 20)
        snap("home-library", app, tree: true)
        sample.tap()
        wait(app.staticTexts["逐字稿已完成"], 8)
        sleep(1)
        snap("recording-top", app, tree: true)
        app.swipeUp()
        snap("recording-mid", app)
        app.swipeUp()
        snap("recording-bottom", app, tree: true)
        app.swipeDown(); app.swipeDown()

        menu(app, "轉錄設定")
        snap("transcribe-options", app, tree: true)
        app.swipeUp()
        snap("transcribe-options-bottom", app)
        tap(app.buttons["取消"], "cancel transcription options")

        menu(app, "分析一段錄音")
        snap("analysis", app, tree: true)
        tap(app.buttons["取消"], "cancel analysis")

        menu(app, "重新命名")
        snap("rename", app, tree: true)
        tap(app.buttons["取消"], "cancel rename")

        menu(app, "匯入 BlackBear 結果檔（JSON）")
        sleep(1)
        snap("exchange", app, tree: true)
        cancelSystemSheet(app, "exchange dialog")

        menu(app, "刪除錄音和逐字稿")
        snap("delete-confirm", app, tree: true)
        cancelSystemSheet(app, "delete dialog")

        tap(app.buttons["transcript.export"], "export button")
        snap("export-menu", app, tree: true)
        tap(app.buttons["複製逐字稿"], "copy transcript")
        snap("after-copy", app)
        tap(app.buttons["transcript.export"], "export button")
        if tap(app.buttons["純文字（TXT）"], "export txt") {
            sleep(3)
            snap("share-sheet", app, tree: true)
            closeShareSheet(app)
        }

        menu(app, "在原音找關鍵字")
        if wait(app.buttons["audioSearch.run"], 4) {
            snap("audio-search", app, tree: true)
            tap(app.buttons["完成"], "close audio search")
        }

        let cue = app.buttons.containing(.staticText, identifier: "老街那邊可以先問陳老師。").firstMatch
        if wait(cue, 4) {
            cue.press(forDuration: 1.2)
            sleep(1)
            snap("cue-context-menu", app, tree: true)
            dismissPopover(app)
            cue.tap()
            wait(app.navigationBars["校對逐字稿"], 5)
            snap("edit-cue", app, tree: true)
            app.swipeUp()
            snap("edit-cue-bottom", app)
            tap(app.buttons["取消"], "cancel edit")
        }

        if tap(app.buttons["核對台灣專名"], "term audit") {
            sleep(1)
            snap("term-audit", app)
        }
        if tap(app.buttons["playback.toggle"], "play") {
            sleep(2)
            snap("playing", app, tree: true)
            tap(app.buttons["playback.toggle"], "pause")
        }
        back(app)
        let search = app.searchFields.firstMatch
        if tap(search, "home search") {
            search.typeText("陳老師")
            sleep(1)
            snap("search-results", app, tree: true)
        }
    }

    @MainActor
    func testC_WatchDraft() {
        tour = "C"
        let app = launch(["BLACKBEAR_UI_FIXTURE": "1", "BLACKBEAR_UI_WATCH_FIXTURE": "correction"])
        let watch = app.buttons.containing(.staticText, identifier: "Apple Watch 聽寫").firstMatch
        wait(watch, 20)
        snap("home-with-watch", app, tree: true)
        watch.tap()
        sleep(2)
        snap("watch-recording", app, tree: true)
        if app.buttons["watch.correction.keep"].exists {
            snap("watch-correction-sheet", app, tree: true)
            tap(app.buttons["watch.correction.keep"], "keep draft")
            sleep(1)
        }
        app.swipeUp()
        snap("watch-recording-bottom", app, tree: true)
    }

    @MainActor
    func testD_LargeLibrary() {
        tour = "D"
        let app = launch(["BLACKBEAR_UI_FIXTURE": "1", "BLACKBEAR_UI_LARGE_FIXTURE": "1"])
        wait(app.buttons["captions.open"], 25)
        snap("home-large", app)
        app.swipeUp(); app.swipeUp()
        snap("home-large-scrolled", app)
        let long = app.buttons.containing(.staticText, identifier: "長篇壓力測試").firstMatch
        for _ in 0..<12 where !long.isHittable { app.swipeUp() }
        if tap(long, "long transcript") {
            sleep(2)
            snap("long-transcript", app, tree: true)
            if tap(app.buttons["review.filter"], "review filter") {
                sleep(1)
                snap("long-review-only", app)
            }
            let filter = app.textFields["review.search"]
            if tap(filter, "transcript search") {
                filter.typeText("陳老師")
                sleep(1)
                snap("long-filtered", app)
            }
        }
    }

    @MainActor
    func testE_LiveAndVideo() {
        tour = "E"
        var app = launch(["BLACKBEAR_UI_FIXTURE": "1", "BLACKBEAR_LIVE_UI_FIXTURE": "1"])
        wait(app.buttons["live.stop"], 20)
        snap("live", app, tree: true)
        tap(app.buttons["live.stop"], "stop live")
        sleep(2)
        snap("live-saved", app, tree: true)
        app.swipeUp()
        snap("live-saved-bottom", app)
        app.terminate()

        app = launch(["BLACKBEAR_UI_FIXTURE": "1", "BLACKBEAR_LIVE_UI_FIXTURE": "video"])
        wait(app.buttons["live.stop"], 20)
        snap("video-live", app, tree: true)
        XCUIDevice.shared.orientation = .landscapeLeft
        sleep(2)
        snap("video-live-landscape", app)
        XCUIDevice.shared.orientation = .portrait
        sleep(1)
        tap(app.buttons["live.stop"], "stop video")
        sleep(3)
        snap("video-saved", app, tree: true)
    }

    @MainActor
    func testF_DarkModeAndLargeText() {
        tour = "F"
        XCUIDevice.shared.appearance = .dark
        var app = launch(["BLACKBEAR_UI_FIXTURE": "1"])
        let sample = app.buttons.containing(.staticText, identifier: "地方訪談：鐵道與老街").firstMatch
        wait(sample, 20)
        snap("dark-home", app)
        sample.tap()
        sleep(2)
        snap("dark-recording", app)
        tap(app.buttons["transcript.export"], "export")
        snap("dark-export", app)
        cancelSystemSheet(app, "export dialog")
        back(app)
        tap(app.buttons["captions.open"], "live card")
        snap("dark-live-setup", app)
        tap(app.buttons["取消"], "cancel")
        app.terminate()
        XCUIDevice.shared.appearance = .light

        app = launch(["BLACKBEAR_UI_FIXTURE": "1"], args: ["-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityXL"])
        wait(app.buttons["captions.open"], 20)
        snap("xl-home", app, tree: true)
        app.swipeUp()
        snap("xl-home-scrolled", app)
        let xlSample = app.buttons.containing(.staticText, identifier: "地方訪談：鐵道與老街").firstMatch
        for _ in 0..<4 where !xlSample.isHittable { app.swipeUp() }
        if tap(xlSample, "sample (XL)") {
            sleep(2)
            snap("xl-recording", app, tree: true)
            app.swipeUp()
            snap("xl-recording-scrolled", app)
            back(app)
        }
        app.swipeDown(); app.swipeDown()
        tap(app.buttons["captions.open"], "live card (XL)")
        snap("xl-live-setup", app)
        tap(app.buttons["取消"], "cancel")
        app.terminate()

        app = launch(["BLACKBEAR_UI_FIXTURE": "1"])
        XCUIDevice.shared.orientation = .landscapeLeft
        sleep(2)
        snap("landscape-home", app)
        let landscapeSample = app.buttons.containing(.staticText, identifier: "地方訪談：鐵道與老街").firstMatch
        for _ in 0..<4 where !landscapeSample.isHittable { app.swipeUp() }
        if tap(landscapeSample, "sample (landscape)") {
            sleep(2)
            snap("landscape-recording", app)
        }
    }

    // MARK: Helpers

    @MainActor
    private func launch(_ env: [String: String] = [:], args: [String] = []) -> XCUIApplication {
        let app = XCUIApplication()
        // The people this app is for: Traditional Chinese, Taiwan region.
        app.launchArguments += ["-AppleLanguages", "(zh-Hant-TW)", "-AppleLocale", "zh_TW"] + args
        for (key, value) in env { app.launchEnvironment[key] = value }
        app.launch()
        return app
    }

    @MainActor
    private func snap(_ name: String, _ app: XCUIApplication, tree: Bool = false) {
        step += 1
        let base = tour + String(format: "%02d-", step) + name
        try? XCUIScreen.main.screenshot().pngRepresentation.write(to: dir.appendingPathComponent(base + ".png"))
        if tree {
            try? app.debugDescription.write(to: dir.appendingPathComponent(base + ".txt"), atomically: true, encoding: .utf8)
        }
    }

    private func note(_ text: String) {
        let url = dir.appendingPathComponent("notes.txt")
        let line = "\(tour)\(step): \(text)\n"
        if let handle = try? FileHandle(forWritingTo: url) {
            handle.seekToEndOfFile()
            handle.write(Data(line.utf8))
            try? handle.close()
        } else {
            try? line.write(to: url, atomically: true, encoding: .utf8)
        }
    }

    @discardableResult
    @MainActor
    private func wait(_ element: XCUIElement, _ timeout: TimeInterval) -> Bool {
        let found = element.waitForExistence(timeout: timeout)
        if !found { note("missing: \(element.description)") }
        return found
    }

    @discardableResult
    @MainActor
    private func tap(_ element: XCUIElement, _ what: String, timeout: TimeInterval = 5) -> Bool {
        guard element.waitForExistence(timeout: timeout) else { note("missing: \(what)"); return false }
        if !element.isHittable { note("not hittable: \(what)") }
        element.tap()
        return true
    }

    @MainActor
    private func menu(_ app: XCUIApplication, _ item: String) {
        guard tap(app.buttons["錄音選項"], "options menu") else { return }
        sleep(1)
        if item == "轉錄設定" { snap("options-menu", app, tree: true) }
        tap(app.buttons[item], "menu item " + item)
        sleep(1)
    }

    @MainActor
    private func back(_ app: XCUIApplication) {
        let button = app.navigationBars.buttons.element(boundBy: 0)
        if button.exists { button.tap() } else { note("no back button") }
        sleep(1)
    }

    @MainActor
    private func dismissPopover(_ app: XCUIApplication) {
        app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.04)).tap()
        sleep(1)
    }

    /// Cancels a confirmation dialog or document picker, noting which language its Cancel button is in.
    @MainActor
    private func cancelSystemSheet(_ app: XCUIApplication, _ what: String) {
        for label in ["取消", "Cancel"] where app.buttons[label].exists {
            if label == "Cancel" { note("English Cancel button in \(what)") }
            app.buttons[label].firstMatch.tap()
            sleep(1)
            return
        }
        note("no cancel button in \(what)")
        dismissPopover(app)
    }

    @MainActor
    private func closeShareSheet(_ app: XCUIApplication) {
        for label in ["關閉", "Close"] where app.buttons[label].exists {
            if label == "Close" { note("English Close button in share sheet") }
            app.buttons[label].firstMatch.tap()
            sleep(1)
            return
        }
        app.swipeDown(velocity: .fast)
        sleep(1)
    }
}
