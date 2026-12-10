#if canImport(MLX)
import CryptoKit
import Foundation

/// The manifest and its SHA-256 values are embedded in the signed app.
/// HTTP shards make completed progress survive termination without a server-specific API.
struct BlackBearDownload: Decodable {
    struct Entry: Decodable {
        let path: String
        let bytes: Int64
        let sha256: String
        let shards: [Shard]
    }
    struct Shard: Decodable {
        let name: String
        let bytes: Int64
        let sha256: String
    }
    let format: String
    let release: String
    let base_url: URL
    let files: [Entry]

    static func bundled() -> Self? {
        guard let url=Bundle.main.url(forResource:"BlackBearDownload",withExtension:"json"),
              let data=try? Data(contentsOf:url),
              let catalog=try? JSONDecoder().decode(Self.self,from:data),
              (try? catalog.validate()) != nil else { return nil }
        return catalog
    }

    func validate() throws {
        let bad = NativeBlackBearError.incompatible("模型下載目錄")
        let components = URLComponents(url:base_url,resolvingAgainstBaseURL:false)
        guard format == "blackbear-shards-v1", Self.component(release), release.count <= 80,
              components?.scheme == "https", components?.host != nil,
              components?.user == nil, components?.password == nil, components?.port == nil,
              components?.query == nil, components?.fragment == nil,
              !files.isEmpty, files.count <= 128 else { throw bad }

        var paths = Set<String>(), shardNames = Set<String>()
        for f in files {
            let parts = f.path.split(separator:"/",omittingEmptySubsequences:false).map(String.init)
            let allowed = f.path == NativePackManifest.filename || f.path == "LICENSE" || f.path == "NOTICE"
                || f.path == "blackbear-integrity.json" || f.path == "blackbear-encoder-candidate.json"
                || (parts.count == 2 && parts[0] == "barbet_mlx"
                    && ["config.json","tokenizer.json","model.safetensors","quantization.json"].contains(parts[1]))
                || (parts.count >= 2 && parts[0] == "BlackBearEncoder.mlpackage")
            guard allowed, parts.count <= 12, parts.allSatisfy(Self.component),
                  paths.insert(f.path).inserted, f.bytes>0, f.bytes<=8*1024*1024*1024,
                  Self.hex(f.sha256), !f.shards.isEmpty, f.shards.count <= 512 else { throw bad }
            var count: Int64=0
            for shard in f.shards {
                guard Self.component(shard.name), shardNames.insert(shard.name).inserted,
                      shard.bytes>0, shard.bytes <= 32*1024*1024, Self.hex(shard.sha256) else { throw bad }
                count += shard.bytes
            }
            guard count == f.bytes else { throw bad }
        }
        guard totalBytes <= 8*1024*1024*1024,
              [NativePackManifest.filename,"BlackBearEncoder.mlpackage/Manifest.json",
               "barbet_mlx/config.json","barbet_mlx/tokenizer.json","barbet_mlx/model.safetensors"].allSatisfy(paths.contains),
              !paths.contains(where: { p in paths.contains(where: { $0 != p && $0.hasPrefix(p + "/") }) })
        else { throw bad }
    }

    var totalBytes: Int64 { files.reduce(Int64(0)) { $0 + $1.bytes } }

    private static func component(_ s: String) -> Bool {
        !s.isEmpty && s.count<=160 && s != "." && s != ".." &&
            s.utf8.allSatisfy { c in (48...57).contains(c) || (65...90).contains(c) ||
                (97...122).contains(c) || c==45 || c==46 || c==95 }
    }
    private static func hex(_ s: String) -> Bool {
        s.utf8.count == 64 && s.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
    }

    private final class OriginOnly: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
        let host: String
        init(host:String) { self.host=host }
        func urlSession(_ session: URLSession,task: URLSessionTask,willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest,completionHandler: @escaping (URLRequest?) -> Void) {
            guard let url=request.url, url.scheme == "https", url.host == host, url.port == nil,
                  url.user == nil, url.password == nil else { completionHandler(nil); return }
            completionHandler(request)
        }
    }

    func fetch(cache: URL, progress: @Sendable (Int64) async -> Void) async throws -> URL {
        try validate()
        let fm=FileManager.default
        let base=cache.appendingPathComponent(release,isDirectory:true)
        let product=base.appendingPathComponent("pack",isDirectory:true)
        let state=base.appendingPathComponent("progress.json")
        try fm.createDirectory(at:product,withIntermediateDirectories:true)
        var excluded = cache
        var backup=URLResourceValues()
        backup.isExcludedFromBackup=true
        try excluded.setResourceValues(backup)
        // A crash after append but before its checkpoint only repeats one shard.
        var done=(try? JSONDecoder().decode([String:Int].self,from:Data(contentsOf:state))) ?? [:]
        let cachedBytes = files.reduce(Int64(0)) { count, file in
            let local = product.appendingPathComponent(file.path)
            let size = (try? local.resourceValues(forKeys:[.fileSizeKey]).fileSize) ?? 0
            return count + min(Int64(size),file.bytes)
        }
        if let available=(try? cache.resourceValues(forKeys:[.volumeAvailableCapacityForImportantUsageKey]))?.volumeAvailableCapacityForImportantUsage,
           available < totalBytes-cachedBytes+64*1024*1024 {
            throw NativeBlackBearError.incompatible("裝置空間不足，請先清出下載與模型編譯空間")
        }
        let config=URLSessionConfiguration.ephemeral
        config.urlCache=nil
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.timeoutIntervalForRequest=60
        let session=URLSession(configuration:config,delegate:OriginOnly(host:base_url.host!),delegateQueue:nil)
        defer { session.invalidateAndCancel() }
        let sizeKey: Set<URLResourceKey>=[.fileSizeKey]
        var carried: Int64=0
        for file in files {
            try Task.checkCancellation()
            let dest=product.appendingPathComponent(file.path)
            try fm.createDirectory(at:dest.deletingLastPathComponent(),withIntermediateDirectories:true)
            if !fm.fileExists(atPath:dest.path) {
                _ = fm.createFile(atPath:dest.path,contents:nil)
            }
            let handle=try FileHandle(forWritingTo:dest)
            defer { try? handle.close() }
            var offset = Int64(0)
            var index = max(0,min(done[file.path] ?? 0,file.shards.count))
            let expected=file.shards.prefix(index).reduce(Int64(0)){$0+$1.bytes}
            let existing=Int64((try? dest.resourceValues(forKeys:sizeKey).fileSize) ?? 0)
            if existing<expected { index=0 }
            else { offset=expected }
            try handle.truncate(atOffset:UInt64(offset))
            try handle.seek(toOffset:UInt64(offset))
            await progress(carried+offset)
            if index<file.shards.count {
                for i in index..<file.shards.count {
                    try Task.checkCancellation()
                    let shard=file.shards[i]
                    let url=base_url.appendingPathComponent(shard.name)
                    let (temp,response)=try await session.download(from:url)
                    defer { try? fm.removeItem(at:temp) }
                    guard (response as? HTTPURLResponse)?.statusCode == 200,
                          Int64(try temp.resourceValues(forKeys:sizeKey).fileSize ?? -1) == shard.bytes,
                          try Self.hash(temp) == shard.sha256
                    else { throw NativeBlackBearError.incompatible("模型下載分段驗證失敗") }
                    try Task.checkCancellation()
                    let source=try FileHandle(forReadingFrom:temp)
                    defer { try? source.close() }
                    while let chunk=try source.read(upToCount:1024*1024), !chunk.isEmpty {
                        try handle.write(contentsOf:chunk)
                    }
                    offset += shard.bytes
                    try handle.synchronize()
                    done[file.path]=i+1
                    try JSONEncoder().encode(done).write(to:state,options:.atomic)
                    await progress(carried+offset)
                }
            }
            guard offset == file.bytes, try Self.hash(dest) == file.sha256 else {
                done[file.path]=0
                try JSONEncoder().encode(done).write(to:state,options:.atomic)
                throw NativeBlackBearError.incompatible("模型檔雜湊驗證失敗，請重試")
            }
            carried += file.bytes
        }
        return product
    }

    private static func hash(_ url:URL) throws -> String {
        let f=try FileHandle(forReadingFrom:url)
        defer { try? f.close() }
        var hash=SHA256()
        while let b=try f.read(upToCount:1024*1024), !b.isEmpty {
            try Task.checkCancellation()
            hash.update(data:b)
        }
        return hash.finalize().map { String(format:"%02x",$0) }.joined()
    }
}
#endif
