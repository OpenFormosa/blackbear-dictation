# 黑熊聽寫 · BlackBear Dictation

黑熊聽寫是一個完全離線的 iPhone 與 Apple Watch 聽寫 App。錄音、即時字幕和逐字稿都在裝置上算，原音不會傳到任何伺服器。語音辨識只用開源的 [BlackBear-ASR](https://github.com/OpenFormosa/blackbear-asr) 與 [BlackBear-Flash-ASR](https://github.com/OpenFormosa/blackbear-flash-asr)，不用 Apple 語音辨識，也沒有雲端備援。

<p align="center"><b>繁體中文</b> · <a href="README.en.md">English</a></p>

App Store 上的「黑熊聽寫」由一位獨立開發者以個人帳號發布，免費、沒有廣告與內購。本 repo 是它的原始碼，採 Apache 2.0 授權。OpenFormosa 提供模型，不經營這個 App。

## 為什麼開源

離線聽寫最難的不是模型，而是把模型塞進手機和手錶，並讓長時間錄音穩定。我們把這些工程細節公開，讓其他人可以：

- 看一個真正上架的 App 怎麼在 iPhone 上跑 2.2 億參數的聲學編碼器（Core ML）加 Barbet 解碼器（MLX Swift）。
- 看 Apple Watch 怎麼用 Neural Engine 每 640 毫秒串流辨識，並用 CTC beam search 加 3-gram 語言模型解碼。
- 拿去改成自己的 App，例如換成自己的模型或介面。

## 功能

- **iPhone**：錄音、錄影＋即時字幕、匯入音訊或影片；台灣華語、中英混講、臺語轉華語字幕。可加專有名詞、回聽、改稿、標發言人，匯出 TXT、SRT、VTT、JSON。
- **Apple Watch**：按下開始一直錄到停止（最長 2 小時），放下手腕也繼續錄，邊說邊在錶上出字。停止後傳回 iPhone，可用完整版 BlackBear 逐段校正，先預覽再採用。

## 目錄

| 路徑 | 內容 |
|---|---|
| `App/` | iPhone App（SwiftUI） |
| `WatchApp/` | Apple Watch App、串流 CTC 與 beam search |
| `Core/` | 兩端共用的逐字稿與傳輸格式 |
| `NativeCore/` | Core ML 聲學編碼器、MLX Swift Barbet 解碼器、Pangolin BPE |
| `Tools/` | 模型匯出、量化、打包、語言模型建置與驗證腳本 |
| `Tests/` | Swift 與 Python 測試 |
| `AppStore/` | 商店文案草稿與 iPhone 截圖（模擬器示範資料） |

## 建置

1. 用 Xcode 27 開啟 `BlackBearLocal.xcodeproj`。第一次先跑 `Tools/bootstrap_native.sh` 取得固定版本的 MLX Swift。
2. 在 Signing & Capabilities 選你自己的 Team，並把 Bundle ID `com.example.blackbearlocal` 改成你自己的。本 repo 不含任何簽章、憑證或 App Store Connect 金鑰。
3. 準備模型：iPhone 端見 [NATIVE.md](NATIVE.md) 與 [BUNDLED-RELEASE.md](BUNDLED-RELEASE.md)，手錶端見 [WATCH.md](WATCH.md)。權重不放在本 repo，請從 Hugging Face 的 [OpenFormosa/blackbear-asr](https://huggingface.co/OpenFormosa/blackbear-asr) 與 BlackBear-Flash-ASR 頁面申請下載（填表後自動核准）。
4. 不含模型也能建置與跑 UI 測試：`Tools/check.sh`。測試只用模擬器的示範逐字稿與測試音。

## 文件

- [NATIVE.md](NATIVE.md)：iPhone 端原生推論路徑
- [WATCH.md](WATCH.md)：Apple Watch 串流辨識、Neural Engine、語言模型
- [LONG-RECORDING.md](LONG-RECORDING.md)：長錄音續轉與校對
- [BUNDLED-RELEASE.md](BUNDLED-RELEASE.md)：模型隨 App 封裝與大小
- [OPTIMIZATION.md](OPTIMIZATION.md)：量化與效能實驗
- [AUDIO-EVIDENCE.md](AUDIO-EVIDENCE.md)：在原音找關鍵字
- [PRODUCT-UX.md](PRODUCT-UX.md)、[TAIWAN-MARKET.md](TAIWAN-MARKET.md)：產品定位與競品筆記

部分文件是開發過程的工作筆記，內容可能比程式舊；以程式為準。

## 隱私

App 不收集任何資料：沒有帳號、沒有分析、沒有廣告 SDK、不連網推論。錄音只存在你的裝置上，手錶的錄音在 iPhone 確認收到後才刪除。

## 授權與致謝

- 程式碼：Apache 2.0，見 [LICENSE](LICENSE)。
- 模型：BlackBear-ASR、BlackBear-Flash-ASR 由 [OpenFormosa](https://openformosa.com) 釋出，Apache 2.0，使用前請看各自的模型卡。
- 相依套件：[MLX Swift](https://github.com/ml-explore/mlx-swift)（MIT）、[swift-numerics](https://github.com/apple/swift-numerics)（Apache 2.0）。

歡迎開 issue 或 PR。模型相關問題請到 [blackbear-asr](https://github.com/OpenFormosa/blackbear-asr/issues)。
