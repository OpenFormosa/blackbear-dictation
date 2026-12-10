import Foundation
@main struct CoreChecks {
    static func main() throws {
        precondition(SubtitleDialogue.lines("先到車站。再去鹿港！\nReady? GO") ==
            ["先到車站。", "再去鹿港！", "Ready?", "GO"])
        precondition(SubtitleDialogue.lines("她說：「到了嗎？」我們出發……好！") ==
            ["她說：「到了嗎？」", "我們出發……", "好！"])
        precondition(SubtitleDialogue.lines("到 3.5 公里處集合") == ["到 3.5 公里處集合"])
        precondition(SubtitleDialogue.lines("  \n ").isEmpty)
        var feed = LiveTranscriptFeed()
        feed.receive("  今天在臺北車站  ", at: 0, closesWindow: false)
        precondition(feed.draft == "今天在臺北車站" && feed.current == nil)
        feed.receive("今天在臺北車站集合。", at: 0, closesWindow: false)
        precondition(feed.current?.text == "今天在臺北車站" && feed.draft == "集合。")
        feed.receive("今天在台北公園。", at: 0, closesWindow: false)
        precondition(feed.current?.text == "今天在臺北車站" && feed.draft.isEmpty)
        feed.receive("今天在臺北車站集合。", at: 0, closesWindow: true)
        precondition(feed.segments.map(\.text) == ["今天在臺北車站"] && feed.current == nil)
        feed.receive("（沒有語音）", at: 6.4, closesWindow: true)
        precondition(feed.segments.count == 1 && feed.draft.isEmpty)
        feed.receive("OpenFormosa", at: 12.8, closesWindow: false)
        feed.receive("OpenFormosa 正在錄製", at: 12.8, closesWindow: false)
        feed.advance(to: 32, lagging: true)
        precondition(feed.notice == .lagging && feed.segments.last?.text == "OpenFormosa")
        for i in 5..<105 {
            let time = Double(i) * 6.4
            let text = "第 \(i) 段，先在鹿港集合，再去訪談。"
            feed.receive(text, at: time, closesWindow: false)
            feed.receive(text, at: time, closesWindow: true)
        }
        precondition(feed.segments.count == 102 && feed.segments.first?.start == 0)
        precondition(feed.notice == nil && Set(feed.segments.map(\.id)).count == 102)
        var film = LiveTranscriptFeed()
        film.receive("We are going", at: 0, through: 1.28, closesWindow: false)
        precondition(film.cameraLine(at: 1.28) == "We are going")
        film.receive("We are going to 鹿港。", at: 0, through: 1.92, closesWindow: false)
        precondition(film.cameraLine(at: 1.92) == "We are going to 鹿港。")
        precondition(film.savedCues().first?.text == "We are going" && film.savedCues().first?.end == 1.92)
        film.advance(to: 6.4)
        precondition(film.cameraLine(at: 8) == nil)
        var codeSwitch = LiveTranscriptFeed()
        codeSwitch.receive("Open", at: 0, closesWindow: false)
        codeSwitch.receive("OpenFormosa 在錄影", at: 0, closesWindow: false)
        precondition(codeSwitch.cameraLine(at: 1) == "OpenFormosa 在錄影")
        let video = Recording(title: "影片", audio: "video.mov", containsVideo: true, livePreviewCues: film.savedCues())
        let decodedVideo = try JSONDecoder().decode(Recording.self, from: JSONEncoder().encode(video))
        precondition(decodedVideo == video && decodedVideo.isVideo && decodedVideo.cues.isEmpty)
        precondition(!Recording(title: "純音訊", audio: "audio.mp4", containsVideo: false).isVideo)
        precondition(decodedVideo.searchableCues.first?.text == "We are going")
        var finalVideo = decodedVideo
        finalVideo.cues = [Cue(start: 0, end: 2, text: "正式稿：我們要去鹿港。")]
        precondition(finalVideo.searchableCues == finalVideo.cues)
        let finalSRT = String(decoding: try TranscriptFormat.srt.data(for: finalVideo), as: UTF8.self)
        precondition(finalSRT.contains("00:00:00,000 --> 00:00:02,000") && !finalSRT.contains("We are going"))
        finalVideo.cues = []
        finalVideo.status = .noSpeech
        precondition(finalVideo.searchableCues.isEmpty)
        let longCinema = LiveTranscriptFeed.shortLine(String(repeating: "臺灣", count: 40) + "歡迎")
        precondition(longCinema.count <= 48 && longCinema.hasSuffix("歡迎"))

        // Recorded-video subtitles: pages of at most two lines and 16 units per line; nothing cut, words whole.
        precondition(SubtitlePages.pages("到 3.5 公里處集合") == ["到 3.5 公里處集合"])
        precondition(SubtitlePages.pages("先到車站。再去鹿港！") == ["先到車站。再去鹿港！"])
        let longCue = "今天在臺北車站集合，我們等一下先去大稻埕，再沿著老街走到河邊，請大家記得帶水和備用電池。"
        let longPages = SubtitlePages.pages(longCue)
        precondition(longPages.count >= 2 && longPages.allSatisfy { $0.split(separator: "\n").count <= 2 }, "\(longPages)")
        precondition(longPages.flatMap { $0.split(separator: "\n") }.allSatisfy { SubtitlePages.width($0) <= 16 }, "\(longPages)")
        precondition(longPages.joined().filter { !$0.isNewline } == longCue)
        let english = "We are going to walk along the old street in Lukang and then record the second interview by the river."
        let englishLines = SubtitlePages.lines(english)
        precondition(englishLines.joined(separator: " ") == english, "\(englishLines)")
        precondition(englishLines.allSatisfy { SubtitlePages.width($0) <= 16 }, "\(englishLines)")
        let quoted = SubtitlePages.lines("她說：「我們先到鹿港老街集合，然後再去附近的廟口吃東西」")
        precondition(!quoted.contains { $0.hasSuffix("「") } && !quoted.contains { $0.hasPrefix("」") }, "\(quoted)")
        let timedPages = SubtitlePages.timed(longCue, start: 10, end: 16.4)
        precondition(timedPages.map(\.text) == longPages && timedPages.first?.start == 10 && timedPages.last?.end == 16.4)
        precondition(zip(timedPages, timedPages.dropFirst()).allSatisfy { $0.end == $1.start && $0.start < $0.end })
        precondition(SubtitlePages.page(longCue, start: 10, end: 16.4, at: 10) == longPages.first)
        precondition(SubtitlePages.page(longCue, start: 10, end: 16.4, at: 16.39) == longPages.last)
        precondition(SubtitlePages.page(longCue, start: 10, end: 16.4, at: 20) == longPages.last)
        var paged = Recording(title: "影片", audio: "film.mov", containsVideo: true)
        paged.cues = [Cue(start: 0, end: 6.4, text: longCue), Cue(start: 6.4, end: 8, text: "好。")]
        let pagedSRT = String(decoding: try TranscriptFormat.srt.data(for: paged), as: UTF8.self)
        let entries = pagedSRT.trimmingCharacters(in: .newlines).components(separatedBy: "\n\n")
        precondition(entries.count == longPages.count + 1 && entries.first!.hasPrefix("1\n00:00:00,000 --> "), pagedSRT)
        precondition(entries[longPages.count - 1].contains("--> 00:00:06,400\n" + longPages.last!), pagedSRT)
        precondition(entries.last == "\(longPages.count + 1)\n00:00:06,400 --> 00:00:08,000\n好。", pagedSRT)
        // Fuzz: random mixes of Chinese, English, numbers, quotes and punctuation never lose or overflow text.
        var seed: UInt64 = 20_261_206
        func next(_ n: Int) -> Int { seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407; return Int((seed >> 33) % UInt64(n)) }
        let bits = ["臺北", "車站", "，", "。", "！", "OpenFormosa", " ", "3.5", "公里", "「", "」", "Lukang", "https://openformosa.com/models/blackbear", "？", "鹿港老街", "\n", "the", "(", ")", "😀", "……"]
        for _ in 0..<3_000 {
            let text = (0..<next(40)).map { _ in bits[next(bits.count)] }.joined()
            let pages = SubtitlePages.pages(text)
            let kept = pages.joined().filter { !$0.isWhitespace }
            precondition(kept == text.filter { !$0.isWhitespace }, "lost text: \(text) -> \(pages)")
            for page in pages {
                let lines = page.split(separator: "\n", omittingEmptySubsequences: false)
                precondition(lines.count <= 2 && lines.allSatisfy { !$0.isEmpty && SubtitlePages.width($0) <= 16 }, "overflow: \(text) -> \(pages)")
            }
            let timed = SubtitlePages.timed(text, start: 3, end: 9.4)
            precondition(timed.isEmpty || (timed.first!.start == 3 && timed.last!.end == 9.4))
        }

        feed.stopPreview()
        precondition(feed.segments.count == 102 && feed.notice == .stopped)
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("BearTests-" + UUID().uuidString, isDirectory: true)
        defer { try? fm.removeItem(at: root) }
        let repo = LocalLibrary(root: root)
        try repo.makeRoot()
        let empty = try repo.all()
        precondition(empty.isEmpty)
        var row = Recording(title: "台灣話", audio: "a.wav")
        row.cues = [Cue(start: 59.9996, end: 65.125, text: "臺北 <原音> & project", speaker: "甲", flagged: true),
                    Cue(start: 0, end: 3, text: "歡迎")]
        precondition(PlaybackTime.clamped(-10, duration: 20) == 0)
        precondition(PlaybackTime.clamped(30, duration: 20) == 20)
        precondition(PlaybackTime.clamped(.nan, duration: 20) == 0)
        precondition(PlaybackTime.clamped(12, duration: .infinity) == 12)
        precondition(row.reviewCues(matching: " project  ", flaggedOnly: true).count == 1)
        precondition(row.reviewCues(matching: "甲", flaggedOnly: false).count == 1)
        precondition(row.reviewCues(matching: "歡迎", flaggedOnly: true).isEmpty)
        row.status = .inProgress
        row.progressSeconds = 60
        try repo.write(row)
        let recovered = try repo.all().first!
        precondition(recovered.status == .interrupted && recovered.progressSeconds == 60 && recovered.cues == row.cues)
        try repo.writeRevision(row)
        precondition(repo.revision(row.id) == row)
        let srt = String(decoding: try TranscriptFormat.srt.data(for: row), as: UTF8.self)
        precondition(srt.hasPrefix("1\n00:00:00,000 --> 00:00:03,000\n歡迎"))
        precondition(srt.contains("00:01:00,000 --> 00:01:05,125"))
        let vtt = String(decoding: try TranscriptFormat.vtt.data(for: row), as: UTF8.self)
        precondition(vtt.hasPrefix("WEBVTT\n\n") && vtt.contains("&lt;原音&gt; &amp;"))
        let cues = try JSONDecoder().decode([Cue].self, from: TranscriptFormat.json.data(for: row))
        precondition(cues.count == 2 && cues[0].text == "歡迎" && cues[1].flagged)
        try Data("audio".utf8).write(to: repo.audioURL(row))
        try repo.remove(row)
        let deleted = try repo.all()
        precondition(deleted.isEmpty && repo.revision(row.id) == nil && !fm.fileExists(atPath: repo.audioURL(row).path))
        // Verify journal replay, including a silent window and skipped stale data.
        var longer=Recording(title:"長篇訪談",audio:"longer.wav")
        longer.status = .inProgress
        let run=UUID()
        longer.transcriptionRun=run
        let settings=SavedTranscription(modelID:"test-model",language:"nan",hotwords:"臺北車站",
                                  punctuation:false,outputJSON:false,customInstruction:"保留專名",
                                  task:"asr_nan",prompt:"保留專名")
        longer.transcriptionSettings=settings
        try repo.write(longer)
        let voiced=Cue(start:0,end:6.4,text:"今仔日",speaker:"乙")
        let zero=TranscriptDelta(from:0,to:6.4,cue:voiced)
        try repo.writeDelta(zero,recording:longer.id,run:run)
        try repo.writeDelta(TranscriptDelta(from:6.4,to:12.8,cue:nil),recording:longer.id,run:run)
        // A missing interval must never be skipped.
        try repo.writeDelta(TranscriptDelta(from:19.2,to:25.6,cue:nil),recording:longer.id,run:run)
        let afterCrash=try repo.all().first!
        precondition(afterCrash.status == .interrupted && afterCrash.progressSeconds==12.8)
        precondition(afterCrash.cues == [voiced] && afterCrash.transcriptionSettings==settings)
        try repo.write(afterCrash) // interruption between compacted write and cleanup
        let withoutDuplicates=try repo.all().first!
        precondition(withoutDuplicates == afterCrash)
        repo.clearDeltas(longer.id,run:run)
        let legacyData=try JSONEncoder().encode(Recording(title:"舊稿",audio:"old.caf"))
        var legacy=try JSONSerialization.jsonObject(with:legacyData) as! [String:Any]
        legacy.removeValue(forKey:"transcriptionRun")
        legacy.removeValue(forKey:"transcriptionSettings")
        let decoded=try JSONDecoder().decode(Recording.self,from:JSONSerialization.data(withJSONObject:legacy))
        precondition(decoded.transcriptionSettings==nil && decoded.transcriptionRun==nil)
        let overlapping=Cue(start:2,end:3,text:"擦肩而過")
        let later=Cue(start:8,end:10,text:"下一段")
        let index=PlaybackCueIndex([later,voiced,overlapping])
        precondition(index.cue(at:0)==voiced.id && index.cue(at:2.5)==overlapping.id && index.cue(at:3)==voiced.id)
        precondition(index.cue(at:7)==nil && index.cue(at:8)==later.id && index.cue(at:10)==nil)
        precondition(index.cue(at:.nan)==nil)
        precondition(TermPreset.list(" 臺北車站、 OpenFormosa\nopenformosa；研究 ").count==3)
        let plain="請將這段語音逐字轉寫成文字。"
        precondition(TermPreset.appendSegmentHint(to:plain,selectedWords:"國喬、QoQ",explicitlySelected:false)==plain)
        precondition(TermPreset.appendSegmentHint(to:plain,selectedWords:"",explicitlySelected:true)==plain)
        let targeted=TermPreset.appendSegmentHint(to:plain,selectedWords:" 國喬 ",explicitlySelected:true)
        precondition(targeted.contains("可能出現的詞：國喬") && !targeted.contains("QoQ"))
        let oldHint=SavedTranscription(modelID:"old",language:"zh",hotwords:"國喬",punctuation:true,
                                      outputJSON:false,customInstruction:"",task:"asr_zh",prompt:targeted)
        let decodedOldHint=try JSONDecoder().decode(SavedTranscription.self,from:JSONEncoder().encode(oldHint))
        precondition(decodedOldHint.usesLegacySessionHotwords && decodedOldHint.segmentation==nil)
        var newHint=oldHint
        newHint.segmentation = .pauseAwareV1
        let decodedNewHint=try JSONDecoder().decode(SavedTranscription.self,from:JSONEncoder().encode(newHint))
        precondition(!decodedNewHint.usesLegacySessionHotwords && decodedNewHint.segmentation == .pauseAwareV1)
        precondition(abs(PauseBoundary.readEnd(from:0,duration:6.410)-6.1)<0.0001)
        precondition(PauseBoundary.readEnd(from:6.1,duration:6.410)==6.410)
        precondition(PauseBoundary.readEnd(from:0,duration:6.8)==6.4)
        var possiblePause=[Float](repeating:0.1,count:102_400)
        possiblePause.replaceSubrange(86_400..<91_520,with:[Float](repeating:0.001,count:5_120))
        guard let boundary=PauseBoundary.cutSample(in:possiblePause) else { preconditionFailure("missing quiet boundary") }
        precondition((87_680...90_240).contains(boundary))
        precondition(PauseBoundary.cutSample(in:[Float](repeating:0.05,count:102_400))==nil)
        precondition(PauseBoundary.cutSample(in:[Float](repeating:0.0,count:102_400))==nil)
        precondition(PauseBoundary.cutSample(in:[Float](repeating:0.0001,count:102_400))==nil)
        var tooBrief=[Float](repeating:0.1,count:102_400)
        tooBrief.replaceSubrange(87_040..<88_320,with:[Float](repeating:0,count:1280))
        precondition(PauseBoundary.cutSample(in:tooBrief)==nil)
        possiblePause[0] = .nan
        precondition(PauseBoundary.cutSample(in:possiblePause)==nil)
        var longSession=Recording(title:"45 分鐘覆蓋",audio:"synthetic.wav")
        var count=0
        while longSession.progressSeconds<2700 {
            let from=longSession.progressSeconds
            let proposed=count.isMultiple(of:2) ? Double(boundary)/16_000 : 6.4
            let to=min(from+proposed,2700)
            let delta=TranscriptDelta(from:from,to:to,cue:count.isMultiple(of:7) ? nil : Cue(start:from,end:to,text:"段落"))
            precondition(delta.apply(to:&longSession))
            count+=1
        }
        precondition(count>420 && longSession.progressSeconds==2700)
        precondition(zip(longSession.cues,longSession.cues.dropFirst()).allSatisfy { $0.0.end <= $0.1.start })
        precondition(TermPreset.list((1...20).map(String.init).joined(separator:"、")).count==10)
        let profile=TaiwanCaptureProfile(mode:.taigiMandarin,words:"鹿港、API")
        var taiwan=Recording(title:"口述史",audio:"oral.caf")
        taiwan.captureProfile=profile
        taiwan.glossary=profile.words
        taiwan.cues=[Cue(start:0,end:2,text:"我們在鹿港集合，稍後看 ＡＰＩ 文件。"),
                     Cue(start:2,end:4,text:"a rapid overview",speaker:"API")]
        let roundTrip=try JSONDecoder().decode(Recording.self,from:JSONEncoder().encode(taiwan))
        precondition(roundTrip.captureProfile==profile && roundTrip.taiwanOutputNote=="台語 → 華語字幕")
        precondition(taiwan.termHitCounts()==[TermHit(term:"鹿港",count:1),TermHit(term:"API",count:1)])
        precondition(TermPreset.appears("S1",in:"換到Ｓ１。") && !TermPreset.appears("S1",in:"先做 S10"))
        precondition(TaiwanSpeechMode.mandarinMixed.language=="zh" && TaiwanSpeechMode.taigiMandarin.language=="nan")
        precondition(AudioSearchWindow.seconds(from:"2:10")==130)
        precondition(AudioSearchWindow.seconds(from:"1:02:03.5")==3723.5)
        precondition(AudioSearchWindow.seconds(from:"2:60")==nil)
        precondition(AudioSearchWindow.seconds(from:"2::10")==nil)
        precondition(AudioSearchWindow.seconds(from:"nan")==nil)
        let windows=AudioSearchWindow.plan(start:4,seconds:60,duration:58)
        precondition(windows.count==11 && windows[0].start==4 && windows.last?.end==58)
        precondition(zip(windows,windows.dropFirst()).allSatisfy { $0.1.start<$0.0.end })
        precondition(windows.allSatisfy { $0.end-$0.start<6.401 })
        precondition(AudioSearchWindow.plan(start:4,seconds:181,duration:300).isEmpty)
        precondition(AudioKeywordVerdict.parse("「有。」") == .yes && AudioKeywordVerdict.parse("没有。") == .no)
        precondition(AudioKeywordVerdict.parse("有可能提到，但無法確定。") == .unclear)
        let clip=Finding(question:"尋詞",answer:"候選",source:nil,sourceTime:2,sourceEnd:7)
        let savedClip=try JSONDecoder().decode(Finding.self,from:JSONEncoder().encode(clip))
        precondition(savedClip==clip)
        print("PASS: atomic journal recovery, legacy settings, clip lookup, review, export, deletion")
    }
}
