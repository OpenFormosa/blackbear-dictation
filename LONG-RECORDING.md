# 黑熊聽寫 v0.6 候選：長錄音與校對工作流

此版疊加 v0.5 的實驗工具，但不把 W4/W8 候選設成預設，也不移除錄音、匯入、進階提示或匯出。辨識模型仍只用 BlackBear。

## 使用者流程

- **中斷不重來**：每個完成的最長 6.4 秒視窗先落盤，靜音也記進度；正常暫停、完成時合併。閃退後順序重播已寫入的連續區間。續轉沿用已記錄的語言、術語、提示和模型版本；同版且已保存設定可一鍵續轉。若更換模型或設定，提示重新轉錄並保留上一版；舊版未保存的設定需要確認。
- **長稿少卡頓**：一個音檔轉錄工作重用 AVAudioFile、AVAudioPCMBuffer 和轉換器。轉換器仍在各段重設，以保留現有窗口行為。[AVAudioConverter reset](https://developer.apple.com/documentation/avfaudio/avaudioconverter/reset())。不支援 AVAudioFile 的影片仍使用既有的逐段抽音路徑。播放時間在播放器獨立更新，長稿清單只在播放段落變更或逐字稿內容改變時跟著更新。
- **少按幾次就能確認**：編輯頁有「回聽這一段」及「儲存並回聽」，段落播完會停，原音以 [AVPlayerItem 的播放終點](https://developer.apple.com/documentation/avfoundation/avplayeritem/forwardplaybackendtime) 限定。原本點時間戳持續播放的操作仍然保留。從逐字稿找不到目前位置，可按「回到正在播放的段落」。
- **先拿走可用部分**：不用等整份完成就可匯出目前已儲存的片段，輸出檔名清楚標示「部分逐字稿」。真的寫入失敗時，編輯頁保留內容供重試，不會直接關閉。

## 檢查與資料限制

- `python3 Tools/check_long_capture_io.py --minutes 45` 對 422 個合成文字視窗計數：逐段重寫完整 JSON 約 18.61 MB；改寫增量、每 32 段合併約 0.80 MB（少 95.7% 的 JSON payload）。**不是實體 iPhone 的 I/O、速度、續航或 45 分鐘錄音測試，也不含檔案系統開銷。**
- 雲端既有 7 個 Python 測試通過。新增的 Swift 測試覆蓋中斷後重放、跳過空缺防止漏段、已納入快照的段落不重複、舊稿解碼、錯開及重疊時間的回聽查找。新增 XCUITest 步驟驗證編輯內回聽、標記與儲存後回聽。**Mac 離線，Swift／Xcode 的新增測試尚未執行。**
- Mac 上需以現有模型做 `Tools/check.sh`、模擬器 UI 測試，再真機驗證 CAF/M4A/WAV 的 PCM 擷取、錄到一半鎖屏、重啟後接續、45 分鐘實際耗電及熱量，並沿用 v0.5 音檔矩陣驗證量化選項。還沒做到字級對齊、不承諾影片重複解碼已消除，沒有發布模型下載主機。

### Audio-only background listening (1.0.0 build 14)

Start **即時聽寫** while the app is visible and the microphone is authorized. During app switching or lock, the audio session and open device-local audio file continue; no recording starts on its own. The clock follows recorded samples, not elapsed wall time. Stop, hardware interruption, or capture failure ends the audio session and saves the usable recording. Camera capture closes and saves instead of pretending the camera can continue in the background.

The current device BlackBear decoder uses Metal, so its live preview pauses when the app loses focus and resumes on return. For a long gap, the preview can skip beyond its rolling buffer; **轉錄完整錄音** uses the whole saved audio, not only previewed sections. Background and on-screen paths do not use Apple Speech, network recognition, or background audio playback to stay awake. The time beside a script block is the source window's time, not a sentence-level or speaker-turn estimate.

Physical QA before release: record a known phrase in foreground, another after 60 s locked and another after 60 s in a different app. Return and stop; check the audio duration and all three phrases in complete transcription. Repeat with an incoming call, Bluetooth route changes, low free storage and lock twice. Confirm the mic indicator is gone after stopping, no quiet background launch starts a recording, and camera recording finalizes separately. Simulator fixture guarantees only app lifecycle, navigation, transcript layout and saved UI state, not real microphone or lock behavior.

### Build 15：收音裝置驗收（iPhone 實機）

1. 各做一段單純錄音、即時聽寫、前／後鏡頭錄影，分別選內建、USB、支援 HFP 的藍牙麥克風。播放原檔並檢查即時字幕與顯示的輸入是否一致。每種路徑以靠近兩個不同麥克風的定向聲音確認實際收音來源，不能只看標籤。
2. 錄製前拔掉上次指定的輸入，確認不能開始；改選「系統自動」後可開始。錄製中拔除輸入，確認停止並保留中斷前原音，且未默默改用內建。
3. 選定外接輸入後切到背景／鎖屏，再回前景；驗證原音完整、退到背景期間沒有假字幕。影片仍遵守原有前景限制。
