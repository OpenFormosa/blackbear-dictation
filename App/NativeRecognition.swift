#if canImport(MLX)
import AVFoundation
import CoreML
import Foundation
import Metal
import MLX

struct NativeOptions: Equatable {
    var language = "zh"
    var hotwords = ""
    var punctuation = true
    var outputJSON = false
    var customInstruction = ""
    var taiwanMode: TaiwanSpeechMode? = nil
    static let languages = [("zh","台灣華語"),("nan","台語 → 華語字幕"),("auto","自動"),
                            ("en","英文（實驗）"),("ja","日文（實驗）"),("hak","客語（實驗）")]
    init() { taiwanMode=nil }
    init(_ profile:TaiwanCaptureProfile) {
        apply(profile.mode)
        hotwords=profile.words
    }
    mutating func apply(_ mode:TaiwanSpeechMode) { taiwanMode=mode; language=mode.language }
    init(_ saved: SavedTranscription) {
        language=saved.language; hotwords=saved.hotwords; punctuation=saved.punctuation
        outputJSON=saved.outputJSON; customInstruction=saved.customInstruction; taiwanMode=saved.taiwanMode
    }
    func saved(modelID:String, segmentation:TranscriptionSegmentation? = .pauseAwareV1) throws -> SavedTranscription {
        let (task,prompt)=try route()
        return SavedTranscription(modelID:modelID,language:language,hotwords:hotwords,
                                  punctuation:punctuation,outputJSON:outputJSON,customInstruction:customInstruction,
                                  task:task,prompt:prompt,taiwanMode:taiwanMode,segmentation:segmentation)
    }
    func route(includeSegmentHotwords:Bool = false) throws -> (String, String) {
        let prompts = ["zh":"請將這段語音逐字轉寫成文字。","nan":"請將這段臺語語音寫成文字。",
                       "auto":"請將這段音訊中的語音或歌詞寫成文字。",
                       "en":"請將這段英語語音逐字轉寫成文字。","ja":"請將這段日語語音逐字轉寫成文字。","hak":"請將這段客語語音寫成文字。"]
        guard var prompt = prompts[language] else { throw NativeBlackBearError.incompatible("language") }
        let custom = Self.clean(customInstruction)
        if !custom.isEmpty { return ("asr_"+language, custom) }
        if let mode=taiwanMode,mode.language==language,!mode.guidance.isEmpty { prompt+=mode.guidance }
        if !punctuation { prompt += "不要加標點符號。" }
        if outputJSON { prompt += "請以 JSON 格式輸出，欄位名稱為 transcript。" }
        return ("asr_"+language, TermPreset.appendSegmentHint(to:prompt,selectedWords:Self.clean(hotwords),
                                                            explicitlySelected:includeSegmentHotwords))
    }
    static func clean(_ s: String) -> String {
        String(s.replacingOccurrences(of: #"<\|[^>]*\|>|\[/?audio\]"#, with: "", options: .regularExpression).prefix(800))
    }
}

/// Source whose bytes are owned by the signed app, not copied to Application Support.
struct BundledBlackBear: Decodable, Sendable {
    let format:String
    let checkpoint:String
    let fingerprint:String
    let model_bytes:Int64
    static let name="BlackBearNative"
    static let stamp="blackbear-embedded.json"
    static func read(_ folder:URL)->Self? {
        guard let data=try? Data(contentsOf:folder.appendingPathComponent(Self.stamp)),
              let stamp=try? JSONDecoder().decode(Self.self,from:data), stamp.format=="blackbear-embedded-v1",
              stamp.fingerprint.utf8.count==64, stamp.model_bytes>0,
              let manifest=try? NativePackManifest.read(folder), manifest.checkpoint==stamp.checkpoint,
              FileManager.default.fileExists(atPath:folder.appendingPathComponent("BlackBearEncoder.mlmodelc").path),
              FileManager.default.fileExists(atPath:folder.appendingPathComponent("barbet_mlx/model.safetensors").path)
        else { return nil }
        return stamp
    }
    var modelID:String { checkpoint+":bundle:"+fingerprint }
}

actor PhoneBlackBear {
    private let root: URL
    private let bundledRoot: URL?
    private var loadedRoot: URL?
    private let acousticCompute: MLComputeUnits
    private var manifest: NativePackManifest?
    private var encoder: NativeAcoustic?
    private var decoder: NativeBarbet?
    private struct PromptKey: Hashable { let task: String; let prompt: String }
    private var prefixCache = [PromptKey: [Int32]]()
    init(root:URL, bundledRoot:URL?=nil, acousticCompute:MLComputeUnits = .all) {
        self.root=root; self.bundledRoot=bundledRoot; self.acousticCompute=acousticCompute
    }
    func clear() { encoder=nil; decoder=nil; manifest=nil; loadedRoot=nil; prefixCache.removeAll() }

    struct InferenceTiming: Codable {
        let text: String
        let rawTokens: Int
        let loadSeconds: Double
        let acousticSeconds: Double
        let prefillSeconds: Double
        let firstTokenSeconds: Double
        let wallSeconds: Double
    }

    func inference(pcm:[Float],task:String,prompt:String,maxTokens:Int,legacy:Bool=false) throws -> String {
        try profile(pcm:pcm,task:task,prompt:prompt,maxTokens:maxTokens,legacy:legacy).text
    }

    func profile(pcm:[Float],task:String,prompt:String,maxTokens:Int,legacy:Bool=false) throws -> InferenceTiming {
        let folder=legacy ? root : (bundledRoot ?? root)
        let readOnly=bundledRoot.map { $0 == folder } ?? false
        #if targetEnvironment(simulator)
        return try Device.withDefaultDevice(.cpu) {
            try run(pcm:pcm,task:task,prompt:prompt,maxTokens:maxTokens,folder:folder,readOnly:readOnly)
        }
        #else
        guard let gpu = MTLCreateSystemDefaultDevice(), gpu.supportsFamily(.apple8)
        else { throw NativeBlackBearError.incompatible("此裝置尚未通過原生 Metal 推論的最低硬體檢查") }
        return try run(pcm:pcm,task:task,prompt:prompt,maxTokens:maxTokens,folder:folder,readOnly:readOnly)
        #endif
    }

    private func run(pcm:[Float],task:String,prompt:String,maxTokens:Int,folder:URL,readOnly:Bool) throws -> InferenceTiming {
        let clock=ProcessInfo.processInfo
        let start=clock.systemUptime
        try Task.checkCancellation()
        try ensureLoaded(at:folder,readOnly:readOnly)
        try Task.checkCancellation()
        let loaded=clock.systemUptime
        guard let encoder, let decoder, let manifest else { throw NativeBlackBearError.packMissing }
        let frames = try encoder.project(pcm, task: task)
        try Task.checkCancellation()
        let encoded=clock.systemUptime
        let key = PromptKey(task:task,prompt:prompt)
        let prefix: [Int32]
        if let cached = prefixCache[key] { prefix = cached }
        else {
            prefix = try decoder.tokenizer.encode("<|user_channel|>"+prompt+"\n\n[audio]\n")
            if prefixCache.count >= 32 { prefixCache.removeAll(keepingCapacity:true) }
            prefixCache[key] = prefix
        }
        let decodeStart=clock.systemUptime
        let result = try decoder.decode(audio: MLXArray(frames.values,[frames.frames,manifest.hidden_size]),prefix: prefix,
                                        suffix: manifest.suffix_ids,maxTokens: maxTokens)
        return InferenceTiming(text:result.text,rawTokens:result.rawIDs.count,loadSeconds:loaded-start,
                               acousticSeconds:encoded-loaded,prefillSeconds:result.prefillSeconds,
                               firstTokenSeconds:decodeStart+result.firstTokenSeconds-start,
                               wallSeconds:clock.systemUptime-start)
    }
    private func ensureLoaded(at folder:URL,readOnly:Bool) throws {
        if loadedRoot==folder,encoder != nil,decoder != nil { return }
        if loadedRoot != folder { clear() }
        guard FileManager.default.fileExists(atPath: folder.appendingPathComponent(NativePackManifest.filename).path)
        else { throw NativeBlackBearError.packMissing }
        let info = try NativePackManifest.read(folder)
        let ready = folder.appendingPathComponent("BlackBearEncoder.mlmodelc")
        let package = folder.appendingPathComponent("BlackBearEncoder.mlpackage")
        if !FileManager.default.fileExists(atPath: ready.path) {
            guard !readOnly else { throw NativeBlackBearError.incompatible("內建模型缺少預編譯的編碼器") }
            let tmp = try MLModel.compileModel(at: package)
            defer { try? FileManager.default.removeItem(at: tmp) }
            try FileManager.default.copyItem(at: tmp, to: ready)
        }
        #if targetEnvironment(simulator)
        let enc = try NativeAcoustic(url: ready, sampleCount: info.sample_count, hidden: info.hidden_size, tasks: info.tasks,compute:.cpuOnly)
        #else
        let enc = try NativeAcoustic(url: ready, sampleCount: info.sample_count, hidden: info.hidden_size, tasks: info.tasks,
                                     compute:acousticCompute)
        #endif
        let dec = try NativeBarbet(folder: folder.appendingPathComponent("barbet_mlx"),eos: info.eos_id,vocab: info.vocab)
        guard try dec.tokenizer.encode("\n[/audio]\n<|assistant_channel|>") == info.suffix_ids else {
            throw NativeBlackBearError.incompatible("tokenizer parity")
        }
        manifest=info; encoder=enc; decoder=dec; loadedRoot=folder
    }

    func removeLegacyPack() throws {
        guard bundledRoot != nil else { throw NativeBlackBearError.packMissing }
        if loadedRoot == root { clear() }
        if FileManager.default.fileExists(atPath:root.path) { try FileManager.default.removeItem(at:root) }
    }

    func install(from folder: URL, managedDownload: Bool = false) throws {
        let access = folder.startAccessingSecurityScopedResource()
        defer { if access { folder.stopAccessingSecurityScopedResource() } }
        let fm = FileManager.default
        let keys: Set<URLResourceKey>=[.isSymbolicLinkKey,.isDirectoryKey,.isRegularFileKey]
        func checkTree(_ directory:URL) throws {
            guard let entries=fm.enumerator(at:directory,includingPropertiesForKeys:Array(keys),
                                            options:[]) else { throw NativeBlackBearError.packMissing }
            for case let url as URL in entries {
                let v=try url.resourceValues(forKeys:keys)
                guard v.isSymbolicLink != true, v.isRegularFile == true || v.isDirectory == true
                else { throw NativeBlackBearError.incompatible("invalid model file") }
            }
        }
        let info = try NativePackManifest.read(folder)
        let parent = root.deletingLastPathComponent()
        let staging = managedDownload ? folder : parent.appendingPathComponent(".blackbear-install-"+UUID().uuidString)
        if !managedDownload { try fm.createDirectory(at:staging,withIntermediateDirectories:true) }
        defer { if !managedDownload { try? fm.removeItem(at:staging) } }
        var staged = staging
        var attributes = URLResourceValues(); attributes.isExcludedFromBackup = true
        try staged.setResourceValues(attributes)
        let optional = ["LICENSE","NOTICE","blackbear-encoder-candidate.json"]
        for name in ["barbet_mlx","BlackBearEncoder.mlpackage",NativePackManifest.filename] + optional {
            let item = folder.appendingPathComponent(name)
            if optional.contains(name) && !fm.fileExists(atPath:item.path) { continue }
            let v = try item.resourceValues(forKeys:keys)
            guard v.isSymbolicLink != true else { throw NativeBlackBearError.incompatible("symbolic links") }
            if v.isDirectory == true { try checkTree(item) }
            if !managedDownload { try fm.copyItem(at:item,to:staging.appendingPathComponent(name)) }
        }
        let bundle = staging.appendingPathComponent("barbet_mlx")
        for f in ["tokenizer.json","config.json","model.safetensors"] {
            let file = bundle.appendingPathComponent(f)
            let v = try file.resourceValues(forKeys: [.isRegularFileKey,.isSymbolicLinkKey])
            guard v.isRegularFile == true, v.isSymbolicLink != true else { throw NativeBlackBearError.incompatible(f) }
        }
        let tokenizer = try PangolinBPE(url:bundle.appendingPathComponent("tokenizer.json"))
        guard try tokenizer.encode("\n[/audio]\n<|assistant_channel|>") == info.suffix_ids
        else { throw NativeBlackBearError.incompatible("tokenizer parity") }
        let compiled = staging.appendingPathComponent("BlackBearEncoder.mlmodelc")
        let package = staging.appendingPathComponent("BlackBearEncoder.mlpackage")
        let tmp = try MLModel.compileModel(at:package)
        defer { try? fm.removeItem(at:tmp) }
        // Always compile from the verified .mlpackage; a partial prior attempt
        // may have left a compiled folder. The installed model remains untouched.
        if fm.fileExists(atPath:compiled.path) { try fm.removeItem(at:compiled) }
        try fm.copyItem(at:tmp,to:compiled)
        _ = try NativeAcoustic(url:compiled,sampleCount:info.sample_count,
                               hidden:info.hidden_size,tasks:info.tasks,compute:.cpuOnly)
        try Task.checkCancellation()
        try UUID().uuidString.write(to:staging.appendingPathComponent("installed-generation.txt"),atomically:true,encoding:.utf8)
        if fm.fileExists(atPath: root.path) { _ = try fm.replaceItemAt(root,withItemAt: staging) }
        else { try fm.moveItem(at: staging,to: root) }
        clear()
    }
}

enum PhonePCM {
    /// One open decoder per transcription job. Calls are serialized off the main actor.
    actor Source {
        let media: URL
        private var audio: AVAudioFile?
        private var input: AVAudioPCMBuffer?
        private var output: AVAudioPCMBuffer?
        private var reusableConverter: AVAudioConverter?
        init(_ media:URL) {
            self.media=media
            audio=try? AVAudioFile(forReading:media)
        }
        func samples(start:Double,end:Double) async throws -> [Float] {
            try Task.checkCancellation()
            guard let file=audio else { return try await PhonePCM.videoSamples(media,start:start,end:end) }
            let format=file.processingFormat
            let index=AVAudioFramePosition((start*format.sampleRate).rounded())
            let endIndex=AVAudioFramePosition((end*format.sampleRate).rounded())
            let remaining=min(endIndex,file.length)-index
            guard remaining>0,remaining<=Int64(UInt32.max) else { throw NativeBlackBearError.unsupportedAudio }
            let count=AVAudioFrameCount(remaining)
            if input == nil || input!.frameCapacity<count { input=AVAudioPCMBuffer(pcmFormat:format,frameCapacity:count) }
            guard let input else { throw NativeBlackBearError.unsupportedAudio }
            if file.framePosition != index { file.framePosition=index }
            try file.read(into:input,frameCount:count)
            if reusableConverter==nil, let target=PhonePCM.monoFormat() {
                reusableConverter=AVAudioConverter(from:format,to:target)
            }
            return try PhonePCM.convert(input,using:reusableConverter,reusing:&output)
        }
    }
    static func samples(_ media:URL,start:Double,end:Double) async throws -> [Float] {
        try await Source(media).samples(start:start,end:end)
    }
    private static func videoSamples(_ media:URL,start:Double,end:Double) async throws -> [Float] {
        try Task.checkCancellation()
        let asset = AVURLAsset(url:media)
        let temp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString+".m4a")
        defer { try? FileManager.default.removeItem(at:temp) }
        guard let export = AVAssetExportSession(asset:asset,presetName:AVAssetExportPresetAppleM4A)
        else { throw NativeBlackBearError.unsupportedAudio }
        export.timeRange = CMTimeRange(start: CMTime(seconds:start,preferredTimescale:16000),
                                       duration: CMTime(seconds:end-start,preferredTimescale:16000))
        try await export.export(to:temp,as:.m4a)
        let file = try AVAudioFile(forReading:temp)
        guard file.length > 0, file.length <= Int64(10*file.processingFormat.sampleRate),
              let buffer = AVAudioPCMBuffer(pcmFormat:file.processingFormat,frameCapacity:AVAudioFrameCount(file.length))
        else { throw NativeBlackBearError.unsupportedAudio }
        try file.read(into:buffer)
        var output:AVAudioPCMBuffer?
        return try convert(buffer,using:nil,reusing:&output)
    }
    static func preview(_ raw:[Float],rate:Double) throws -> [Float] {
        guard !raw.isEmpty, let src=AVAudioFormat(commonFormat:.pcmFormatFloat32,sampleRate:rate,channels:1,interleaved:false),
              let buffer = AVAudioPCMBuffer(pcmFormat:src,frameCapacity:AVAudioFrameCount(raw.count)),
              let mono=buffer.floatChannelData?.pointee else { throw NativeBlackBearError.unsupportedAudio }
        buffer.frameLength=AVAudioFrameCount(raw.count)
        raw.withUnsafeBufferPointer { if let p=$0.baseAddress { mono.update(from:p,count:raw.count) } }
        var output:AVAudioPCMBuffer?
        return try convert(buffer,using:nil,reusing:&output)
    }
    private static func monoFormat() -> AVAudioFormat? {
        AVAudioFormat(commonFormat:.pcmFormatFloat32,sampleRate:16000,channels:1,interleaved:false)
    }
    private static func convert(_ input:AVAudioPCMBuffer, using cached:AVAudioConverter?,
                                reusing output:inout AVAudioPCMBuffer?) throws -> [Float] {
        guard let target=monoFormat(),
              let converter=cached ?? AVAudioConverter(from:input.format,to:target)
        else { throw NativeBlackBearError.unsupportedAudio }
        let capacity=AVAudioFrameCount(min(102400,ceil(16000*Double(input.frameLength)/input.format.sampleRate)))
        if output?.frameCapacity != capacity {
            output=AVAudioPCMBuffer(pcmFormat:target,frameCapacity:capacity)
        }
        guard let dst=output, input.frameLength>0 else { throw NativeBlackBearError.unsupportedAudio }
        // Separate windows preserve the same converter boundaries as the baseline.
        converter.reset()
        dst.frameLength=0
        var served = false
        var err: NSError?
        let status = converter.convert(to:dst,error:&err) { _, s in
            if served { s.pointee = .endOfStream; return nil }
            served = true; s.pointee = .haveData; return input
        }
        if status == .error { throw err ?? NativeBlackBearError.unsupportedAudio }
        guard let floats = dst.floatChannelData?.pointee, dst.frameLength > 0
        else { throw NativeBlackBearError.unsupportedAudio }
        return UnsafeBufferPointer(start:floats,count:Int(dst.frameLength)).map { v in
            guard v.isFinite else { return 0 }
            return Float(Int(min(1,max(-1,v))*32767)) / 32768
        }
    }
}
#endif
