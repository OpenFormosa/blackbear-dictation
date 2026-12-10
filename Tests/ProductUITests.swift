import XCTest

final class ProductUITests: XCTestCase {
    override func setUpWithError() throws { continueAfterFailure = false }

    @MainActor
    func testMicrophoneChoiceIsSharedByTheRecordingModes() {
        let app = XCUIApplication()
        app.launchEnvironment["BLACKBEAR_UI_FIXTURE"] = "1"
        app.launchEnvironment["BLACKBEAR_UI_SHOW_CAPTURE_SETUP"] = "1"
        app.launchEnvironment["BLACKBEAR_UI_MIC_FIXTURE"] = "1"
        app.launch()
        let dictation = app.buttons["captions.open"]
        XCTAssertTrue(dictation.waitForExistence(timeout: 10))
        dictation.tap()
        let mic = app.descendants(matching: .any)["capture.microphone"].firstMatch
        XCTAssertTrue(mic.waitForExistence(timeout: 5))
        mic.tap()
        app.buttons["測試 USB 麥克風"].tap()
        XCTAssertTrue(app.staticTexts["測試 USB 麥克風"].waitForExistence(timeout: 4), mic.debugDescription)
        app.buttons["取消"].tap()

        app.buttons["video.open"].tap()
        XCTAssertTrue(app.navigationBars["錄影＋字幕"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["測試 USB 麥克風"].waitForExistence(timeout: 4), mic.debugDescription)
        mic.tap()
        app.buttons["系統自動"].tap()
        app.buttons["取消"].tap()

        app.buttons["capture.primary"].tap()
        XCTAssertTrue(app.navigationBars["錄音"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["系統自動"].waitForExistence(timeout: 4), mic.debugDescription)
        XCTAssertTrue(app.buttons["capture.start"].isEnabled)
    }

    @MainActor
    func testHomeShowsThreePrimaryActionsWithoutScrolling() {
        let app = XCUIApplication()
        app.launchEnvironment["BLACKBEAR_UI_FIXTURE"] = "1"
        app.launchEnvironment["BLACKBEAR_UI_SHOW_CAPTURE_SETUP"] = "1"
        app.launch()

        let live = app.buttons["captions.open"]
        let video = app.buttons["video.open"]
        let importMedia = app.buttons["media.import"]
        let record = app.buttons["capture.primary"]
        XCTAssertTrue(live.waitForExistence(timeout: 12))
        for button in [live, video, importMedia, record] { XCTAssertTrue(button.isHittable, button.identifier) }
        XCTAssertLessThan(live.frame.midY, video.frame.midY)
        XCTAssertLessThan(live.frame.midY, importMedia.frame.midY)
        capture("01-首頁三大功能", app)

        live.tap()
        XCTAssertTrue(app.navigationBars["即時聽寫"].waitForExistence(timeout: 6))
        app.buttons["取消"].tap()
        XCTAssertTrue(live.waitForExistence(timeout: 6))
        XCTAssertFalse(app.buttons["live.stop"].exists)
    }

    @MainActor
    func testCaptureAndReviewWorkspace() {
        let app = XCUIApplication()
        app.launchEnvironment["BLACKBEAR_UI_FIXTURE"] = "1"
        app.launch()

        XCTAssertTrue(app.buttons["capture.primary"].waitForExistence(timeout: 12))
        XCTAssertTrue(app.buttons["capture.primary"].isHittable)
        let sample = app.buttons.containing(.staticText, identifier: "地方訪談：鐵道與老街").firstMatch
        XCTAssertTrue(sample.waitForExistence(timeout: 5))
        capture("01-首頁", app)
        sample.tap()

        XCTAssertTrue(app.staticTexts["逐字稿已完成"].waitForExistence(timeout: 8))
        XCTAssertTrue(app.buttons["playback.toggle"].isHittable)
        let slider = app.descendants(matching: .any)["playback.seek"].firstMatch
        XCTAssertTrue(slider.waitForExistence(timeout: 5))
        let playback = app.buttons["playback.toggle"]
        playback.tap()
        XCTAssertTrue(app.buttons["playback.toggle"].waitForExistence(timeout: 3))
        XCTAssertEqual(app.buttons["playback.toggle"].label, "暫停原音")
        playback.tap()
        let speed = app.buttons["playback.rate"]
        XCTAssertTrue(speed.isHittable)
        speed.tap()
        app.buttons["1.5×"].tap()
        XCTAssertEqual(speed.value as? String, "1.5×")
        capture("02-逐字稿與原音", app)

        let filtered = app.buttons["review.filter"]
        if !filtered.isHittable { app.swipeUp() }
        XCTAssertTrue(filtered.isHittable)
        filtered.tap()
        XCTAssertTrue(app.buttons["review.next"].isEnabled)
        app.buttons["review.next"].tap()
        let flagged = app.buttons.containing(.staticText, identifier: "老街那邊可以先問陳老師。").firstMatch
        XCTAssertTrue(flagged.isHittable)
        flagged.tap()
        XCTAssertTrue(app.navigationBars["校對逐字稿"].waitForExistence(timeout: 5))
        let hotwords=app.buttons["用指定詞重聽這段"]
        for _ in 0..<3 where !hotwords.isHittable { app.swipeUp() }
        XCTAssertTrue(hotwords.isHittable)
        hotwords.tap()
        XCTAssertTrue(app.descendants(matching:.any)["review.hotwords.glossary"].firstMatch.waitForExistence(timeout:4))
        XCTAssertFalse(app.buttons["review.hotwords.preview"].isEnabled)
        hotwords.tap()
        let clip=app.buttons["review.clip.play"]
        for _ in 0..<3 where !clip.isHittable { app.swipeDown() }
        XCTAssertTrue(clip.isHittable)
        clip.tap()
        XCTAssertEqual(clip.label,"停止這段")
        clip.tap()
        XCTAssertEqual(clip.label,"回聽這一段")
        // Opening a flagged segment to fix it is the review: the flag starts off, so saving clears it.
        let flagSwitch = app.switches["review.clip.flag"]
        XCTAssertEqual(flagSwitch.value as? String, "0")
        let saveReplay=app.buttons["review.clip.saveReplay"]
        for _ in 0..<3 where !saveReplay.isHittable { app.swipeUp() }
        XCTAssertTrue(saveReplay.isHittable)
        saveReplay.tap()
        let canPause=NSPredicate(format:"label == %@", "暫停原音")
        XCTAssertEqual(XCTWaiter.wait(for:[XCTNSPredicateExpectation(predicate:canPause,object:playback)],timeout:3), .completed)
        playback.tap()
        let reviewCount = XCTNSPredicateExpectation(predicate: NSPredicate(format: "value == %@", "1"), object: filtered)
        XCTAssertEqual(XCTWaiter.wait(for: [reviewCount], timeout: 4), .completed)

        app.buttons["transcript.export"].tap()
        XCTAssertTrue(app.buttons["影片字幕（SRT）"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["分享原始音訊或影片"].exists)
        capture("03-匯出", app)
    }

    @MainActor
    func testTaiwanTermsDistinguishDraftFromAudio() {
        let app=XCUIApplication()
        app.launchEnvironment["BLACKBEAR_UI_FIXTURE"]="1"
        app.launch()
        let sample=app.buttons.containing(.staticText,identifier:"地方訪談：鐵道與老街").firstMatch
        XCTAssertTrue(sample.waitForExistence(timeout:12))
        sample.tap()
        let panel=app.buttons["核對台灣專名"]
        if !panel.isHittable { app.swipeUp() }
        XCTAssertTrue(panel.isHittable)
        panel.tap()
        let absent=app.buttons["term.audit.鹿港"], present=app.buttons["term.audit.OpenFormosa"]
        if !absent.isHittable { app.swipeUp() }
        XCTAssertTrue(absent.waitForExistence(timeout:4))
        XCTAssertEqual(absent.value as? String,"稿內未出現")
        XCTAssertEqual(present.value as? String,"1 段")
    }

    @MainActor
    func testLiveTranscriptKeepsHistoryAndStopVisible() {
        let app = XCUIApplication()
        app.launchEnvironment["BLACKBEAR_UI_FIXTURE"] = "1"
        app.launchEnvironment["BLACKBEAR_LIVE_UI_FIXTURE"] = "1"
        app.launch()

        let draft = app.staticTexts["live.draft"]
        let stop = app.buttons["live.stop"]
        let latest = app.staticTexts.containing(NSPredicate(format: "label BEGINSWITH %@", "第 13 段")).firstMatch
        XCTAssertTrue(draft.waitForExistence(timeout: 10))
        XCTAssertTrue(draft.isHittable)
        XCTAssertTrue(latest.isHittable)
        XCTAssertTrue(stop.isHittable)
        XCTAssertEqual(draft.label, "接下來想請你說說鹿港的故事。")
        capture("04-即時逐字稿", app)

        let stream = app.scrollViews["live.transcript"]
        let jump = app.buttons["live.jump"]
        stream.swipeDown()
        XCTAssertTrue(jump.waitForExistence(timeout: 4))
        XCTAssertTrue(stop.isHittable)
        let first = app.staticTexts["live.segment.0"]
        for _ in 0..<6 where !first.isHittable { stream.swipeDown() }
        XCTAssertTrue(first.isHittable)
        XCTAssertTrue(jump.isHittable)
        jump.tap()
        XCTAssertTrue(draft.isHittable)
        XCTAssertFalse(jump.exists)
        let large = app.buttons["taiwan.caption.large"]
        let previousValue = large.value as? String
        large.tap()
        XCTAssertNotEqual(large.value as? String, previousValue)
        large.tap()
        stop.tap()
        XCTAssertTrue(app.staticTexts["尚未轉錄"].waitForExistence(timeout: 6))
        app.buttons["transcript.export"].tap()
        XCTAssertTrue(app.buttons["即時字幕預覽（SRT）"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["分享原始音訊或影片"].exists)
    }

    @MainActor
    func testBackgroundReturnKeepsLiveSessionAndOffersFullRecording() {
        let app = XCUIApplication()
        app.launchEnvironment["BLACKBEAR_UI_FIXTURE"] = "1"
        app.launchEnvironment["BLACKBEAR_LIVE_UI_FIXTURE"] = "1"
        app.launch()
        XCTAssertTrue(app.buttons["live.stop"].waitForExistence(timeout: 12))
        XCTAssertTrue(app.staticTexts["live.backgroundHint"].exists)
        XCTAssertTrue(app.staticTexts["即時台詞"].exists)

        XCUIDevice.shared.press(.home)
        XCTAssertEqual(XCTWaiter.wait(for: [XCTNSPredicateExpectation(
            predicate: NSPredicate { _, _ in app.state == .runningBackground || app.state == .runningBackgroundSuspended },
            object: nil)], timeout: 8), .completed)
        app.activate()
        XCTAssertTrue(app.staticTexts["live.backgroundGap"].waitForExistence(timeout: 8))
        XCTAssertTrue(app.staticTexts["live.draft"].exists)
        XCTAssertTrue(app.buttons["live.stop"].isHittable)
        app.buttons["live.stop"].tap()
        XCTAssertTrue(app.staticTexts["尚未轉錄"].waitForExistence(timeout: 8))
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", "背景時段")).firstMatch.exists)
    }

    @MainActor
    func testCinemaOverlayAndTranscriptSwitch() {
        let app = XCUIApplication()
        app.launchEnvironment["BLACKBEAR_UI_FIXTURE"] = "1"
        app.launchEnvironment["BLACKBEAR_LIVE_UI_FIXTURE"] = "video"
        app.launch()
        let overlay = app.staticTexts["接下來想請你說說鹿港的故事。"]
        XCTAssertTrue(overlay.waitForExistence(timeout: 12))
        XCTAssertTrue(app.buttons["live.stop"].isHittable)
        let toggle = app.buttons["live.toggleView"]
        XCTAssertEqual(toggle.label, "顯示逐字稿")
        capture("05-錄影電影字幕", app)
        toggle.tap()
        XCTAssertTrue(app.staticTexts["live.draft"].waitForExistence(timeout: 6))
        XCTAssertEqual(toggle.label, "顯示鏡頭")
        toggle.tap()
        XCTAssertTrue(overlay.waitForExistence(timeout: 6))
    }

    @MainActor
    func testVideoSetupAllowsLensChoiceAndCancel() {
        let app = XCUIApplication()
        app.launchEnvironment["BLACKBEAR_UI_FIXTURE"] = "1"
        app.launchEnvironment["BLACKBEAR_UI_SHOW_CAPTURE_SETUP"] = "1"
        app.launch()

        let video = app.buttons["video.open"]
        XCTAssertTrue(video.waitForExistence(timeout: 12))
        video.tap()
        XCTAssertTrue(app.navigationBars["錄影＋字幕"].waitForExistence(timeout: 6))
        XCTAssertTrue(app.buttons["開始錄影"].isHittable)
        let lens = app.descendants(matching: .any)["video.camera"].firstMatch
        XCTAssertTrue(lens.isHittable)
        lens.tap()
        let front = app.buttons["前鏡頭"]
        XCTAssertTrue(front.waitForExistence(timeout: 4))
        front.tap()
        XCTAssertTrue(app.staticTexts["前鏡頭"].exists || lens.value as? String == "前鏡頭")
        app.buttons["取消"].tap()
        XCTAssertTrue(video.waitForExistence(timeout: 6))
        XCTAssertFalse(app.buttons["live.stop"].exists)
    }

    @MainActor
    private func capture(_ name: String, _ app: XCUIApplication) {
        let attachment = XCTAttachment(screenshot: app.screenshot())
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }
}
