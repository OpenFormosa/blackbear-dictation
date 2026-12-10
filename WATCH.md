# 黑熊聽寫：Apple Watch

## 第一版測試目標

watchOS 11 以上。按下開始後一直錄到按停止，單次最長 2 小時；放下手腕、螢幕變暗也繼續錄。**邊說邊辨識**：錄音時每滿 640 毫秒，錶上就用 BlackBear Flash 的串流編碼器（Neural Engine）跑一步，畫面隨即出字；按停止後只補跑最後不足 640 毫秒的一段就定稿。解碼方式是 **CTC prefix beam search 加 token 3-gram 語言模型**（shallow fusion：`ln P_ctc + α·ln P_lm + β·token 數`）。語言模型建在 Flash 自己的 8192 個 CTC BPE 單位上，以 mmap 讀取，不需另外分詞。沒有內建語言模型的版本才退回 greedy CTC，畫面上的標示會跟著改變。

不連網、不呼叫 Apple Speech、不依賴 iPhone 推論。若辨識失敗，保留待處理錄音供重試或刪除。辨識成功後，錶上只顯示最新逐字稿（超過 1,200 字只顯示最後一段），原音與分段時間戳移進傳送佇列，等 iPhone 確認保存才刪除。資料不納入備份。Flash 本身不加標點、不支援自訂提示詞。錄音中顯示的是草稿，停止後語言模型加上句尾分數，最後幾個字可能改變；只有定稿會存檔與傳回 iPhone。

## 長時間聽寫

- **放下手腕繼續錄**：Watch App 的 `Info.plist`（`WatchApp/Info.plist`，和 Xcode 產生的鍵合併）宣告 `UIBackgroundModes` 的 `audio`。錄音要在前景按下開始；之後放下手腕、螢幕變暗都繼續錄，錶面上方會有麥克風圖示。來電、Siri 等打斷錄音時，停在打斷處並辨識已錄的部分。
- **先寫檔，再從檔案辨識**：錄音直接寫進 `pending.wav`（16-bit、24 kHz、單聲道，每分鐘約 2.9 MB；`WatchWAV.Writer`），每 5 秒更新一次檔頭。辨識器從同一個檔案讀回樣本（`WatchWAV.Reader`），所以落後時音訊不會堆在記憶體，停止後從檔案補完；即時結果和事後重試逐字相同。App 被結束或沒電時，下次開啟會先補好檔頭（`WatchWAV.repair`），再讓你重試。
- **記憶體不隨長度增加**：每步只留後面幾步要讀的音訊，編碼器快取大小固定，前綴樹在節點數翻倍時才壓縮。Mac 上模擬 60 分鐘：記憶體 35 → 45 MB、每步 4.3 毫秒，即時與重試逐字相同，切成 1,452 個 ≤ 6.4 秒的分段。
- **自動停止**：滿 2 小時、錶上可用空間低於 25 MB、或檔案寫不進去時。開始前至少要有 28 MB 可用。
- **畫面**：錄音中和補完時整個畫面不捲動：即時文字（最後約 120 個 token）佔上方，字少時從頂端排起，放不下時最新一行留在畫面裡、舊的從上方淡出（`TailLayout`，文字量完整高度，不會在結尾被截成「…」）；下面固定經過時間和「停止並辨識」。辨識落後 5 秒以上時，時間旁顯示落後多久；停止後顯示還剩多少錄音待補完。重試保留的錄音時顯示進度。
- **實機數字**（Series 8，watchOS 26.6.1，Debug）：Neural Engine 第一次載入約 33 秒，之後每 640 毫秒的音訊約 238 毫秒算完，約 2.7 倍即時。

## 串流辨識與 Neural Engine

- **跟整段辨識同一個結果**：Flash 的編碼器本來就是 chunk-causal（640 毫秒一塊、左側注意力 2.56 秒、卷積只看過去），所以每一步只要帶著每層 128 個 frame 的 K/V 和 30 個 frame 的卷積輸入，就能算出和整段一次推論相同的 frame。第 s 步讀樣本 `[15360s − 1440, 15360s + 15000)`，輸出第 `32s − 1` 到 `32s + 30` 個 frame；錄音結束時最後一步用原本的尾段幾何。排程寫在 `Tools/flash_stream.py` 與 `WatchApp/FlashCTC.swift` 的 `FlashStreamPlan`，兩邊由 `Tests/flash_stream_geometry.json` 對齊，`Tests/test_flash_stream.py` 再拿獨立重寫的原始 frame plan 逐步比對。
- **兩個 Core ML 模型**：`FlashFront.mlmodelc` 是 FP32 log-Mel 前端，在 CPU 跑（很小）；`FlashWatch.mlmodelc` 是 FP16 編碼器加 CTC 頭，學習權重壓成 INT8，給 Neural Engine 跑。分開的原因：圖裡只要有一個 FP32 運算，整個模型就會被排到 CPU。其他為了 Neural Engine 的改寫：張量排成 (B, C, 1, S)、線性層改 1×1 卷積、31 tap 的 depthwise 卷積拆成 11＋10＋10（≥ 16 tap 會退回 CPU）、輸出維持 rank 4。
- **錄音**：`AVAudioEngine` 收音、轉成 24 kHz 單聲道，同時寫進待處理的 WAV 並依序交給辨識。辨識慢於即時也不擋錄音，停止後補完排隊的步驟。中斷或失敗時，待處理錄音用同一套步驟重跑。
- **載入**：App 一打開就在背景載入模型，畫面顯示「正在準備模型」，好了才出現「開始聽寫」；之後一直留在記憶體，進背景也不卸載。第一次用 Neural Engine 載入時，Core ML 要在錶上編譯編碼器，舊錶可能要好幾分鐘。所以 Neural Engine 有時間上限（第一次 45 秒、之後 60 秒），超過、失敗，或 640 毫秒一步跑不完時改用 CPU；兩邊都太慢就用比較快的。逾時後編譯仍在背景繼續，Core ML 會快取，完成後下次開啟再試 Neural Engine；連續三次沒編完就固定用 CPU。結果依模型、App build 與 watchOS 版本記在 UserDefaults。載入失敗時錄音會保留，畫面顯示原因與「重新載入模型」。
- **實機診斷（只有 Debug 版）**：載入過程寫進 App 的 `Documents/diagnostics.log`，例如：用了哪個運算單元、載入時間、每步毫秒數。在 Mac 上用 `xcrun devicectl device copy from --device <手錶> --domain-type appDataContainer --domain-identifier com.example.blackbearlocal.watchkitapp --source Documents/diagnostics.log --destination .` 讀取。要分別量 CPU 與 Neural Engine，先用 `devicectl device copy to` 放一個空的 `Documents/probe.request`，再開 App，結果寫進 `Documents/probe.log`。
- **解碼**：CTC prefix beam search 也是增量的，每步吃進 32 個 frame；任意切法的結果都和整段解碼相同（`Tests/WatchFlashChecks.swift` 隨機切段比對）。前綴樹超過 4096 個節點就壓縮，錄音中記憶體不會一直長。錄音中的文字不顯示還缺位元組的半個中文字。

## 可重建的模型

1. 準備官方 Flash 原始碼、合法取得的同一版本 `model.safetensors`、`config.json`、`tokenizer.json`，及有使用權的臺灣國語短音檔。
2. 在支援 Core ML 的 Mac 安裝 `torch`、`numpy`、`coremltools`、`safetensors`、`soundfile`、`scipy`。本專案的匯出器不處理登入，也不下載權重。
3. 執行：
   ```sh
   python Tools/export_flash_watch.py --flash-source /path/to/blackbear-flash-asr \
     --model /path/to/approved-model --quality-audio /path/to/test.wav \
     --out .build/WatchFlash
   ```
   可重複提供 `--quality-audio`（每段最長 60 秒）。建議測試國語、國英夾雜、接近長度上限的多段錄音。INT8 只壓縮學習權重，錶上以 FP16 計算；Mel 前端整個留在 FP32。三道關卡全過才輸出：
   1. 串流等於原模型：在 PyTorch 逐步跑完的 logit 和原本 `FlashModel` 整段推論相差不超過 0.005，涵蓋各種 chunk 邊界長度與每段測試音檔。
   2. Neural Engine：Core ML 在這台 Mac 的 compute plan 至少把編碼器 95% 的估計成本排在 Neural Engine。錶上的編譯器同一家族，但仍要在實機量。
   3. FP16＋INT8：只能在 FP32 本身幾乎平手（第一、二名 logit 差 < 0.25）的 frame 換字，在有把握的 frame 換字就失敗；語音片段不能辨識成空白；至少一段語音要和 PyTorch 文字完全相同。

   格式（`flash-stream/1`）、chunk 與快取大小、Neural Engine 佔比、Mac 每步毫秒數、每段的換字數與最大差距都寫進 `FlashWatchManifest.json`。加 `--keep-package` 保留兩個 `.mlpackage` 給調參用。
4. 選 Xcode 裡的 `BlackBearWatch` scheme，選好配對的實體錶再執行。確認離線可錄、說話時文字跟得上、可辨識及保存逐字稿，分開量冷啟動、每步耗時、停止到出字、記憶體與耗電。測麥克風拒絕、電話中斷、太短、無聲、長時間錄音（放下手腕、螢幕變暗後仍在錄，抬手回來畫面還在錄）、儲存空間不足自動停止、錄音中結束 App 後重開能重試。記錄錶款與 watchOS。
5. 只有通過上述實機驗收，且確認允許隨 App 發佈權重後，才用 `ruby Tools/watch_target.rb --embed` 將 Watch App 納入 iOS 發行包。原 iOS target 不使用 Flash，不改版號。缺權重的 Debug 版不開放錄音；Watch Release 缺有效權重就建置失敗。隨機測試模型從不進 App。

### 一次重建（`.build` 被清掉後）

`.build/WatchFlash` 與 `.build/WatchLM` 都是產物，不在版本控制裡；被清除後，Debug 版錶上不能錄音，Release 版會建置失敗。素材都在本機時，用一個指令依序重建權重、語言模型、Core ML 匯出與 α/β 調參，全部成功才替換舊檔（不會下載任何東西）：

```sh
PYTHON=/path/to/venv/bin/python BLACKBEAR_ASR_SRC=/path/to/blackbear-asr \
Tools/rebuild_watch_assets.sh --flash-source /path/to/blackbear-flash-asr \
  --quality-audio clip.wav --corpus zh_tw_sentences.txt --corpus-note "來源與授權" \
  --tune-set dev.tsv --tune-audio clips/
```

語料有授權、但還沒有真人語音可調參時，把 `--tune-set`／`--tune-audio` 換成 `--tune-later`；之後用 `Tools/tune_watch_lm.py --write` 補調，Release 才會接受。只做開發測試時改用 `--test-only`，Release 一律拒絕這種語言模型。

目前的語料是 Common Voice 的 zh-TW 句子（`server/data/zh-TW`，commit `eb757bc1`，CC0 1.0），約 1.9 萬句、11 萬個 token。這份語料偏小，正式版想要更好的 3-gram，可以加入其他有授權的語料。合成音只用來做 Mac 端的匯出比對，不能拿來調正式版參數。macOS `say` 輸出是 22.05 kHz，高頻幾乎是數位靜音，Mel 的 log 會放大 FP32 誤差，所以要先加約 −80 dBFS 的底噪，否則匯出器的逐 logit 比對會失敗。真人錄音本來就有底噪，不受影響。

## 3-gram 語言模型

1. 準備有授權的臺灣華語文字（純文字一行一句，或 JSON lines），記下來源與授權。不要用測試音檔的逐字稿。
2. 建模型：
   ```sh
   python Tools/build_watch_lm.py --tokenizer /path/to/flash/tokenizer.json \
     --corpus zh_tw_sentences.txt --corpus-note "來源與授權" --out .build/WatchLM
   ```
   產出 `FlashLM.bin`（BBLM/1：修正版 Kneser-Ney、可剪枝）與 `FlashLMManifest.json`。
3. 用 held-out 語音和錶上同一組串流 Core ML 套件調 α、β（`FlashFront.mlpackage` 要和 `FlashWatch.mlpackage` 放在同一個資料夾）：
   ```sh
   python Tools/tune_watch_lm.py --package .build/WatchFlash/FlashWatch.mlpackage \
     --vocabulary .build/WatchFlash/FlashVocabulary.json --lm .build/WatchLM \
     --set dev.tsv --audio-dir clips/ --write --parity-out .build/watch-work/parity.json
   ```
4. `Tools/embed_watch_flash.sh` 會檢查格式、詞表 SHA-256 是否和模型一致，以及 α、β、beam 範圍。Release 版拒絕 `testOnly` 或還沒調參的語言模型；Debug 版只發出警告。

### 正式版調參：錄真人語音

1. 照 [`Tests/watch_tune_prompts.tsv`](Tests/watch_tune_prompts.tsv) 念 60 句，這些句子不在語言模型語料裡。用平常說話的速度，句子之間停約 1 秒。建議每 10 句錄成一個檔（w01–w10、w11–w20…），念錯只要重錄那一檔。可以用 iPhone 版黑熊聽寫錄音，再用「分享原始音訊或影片」AirDrop 到 Mac，也可以用語音備忘錄；能請不同的人念更好。也可以每句一個檔，檔名用編號（`w01.m4a`）。
2. 轉成調參用的格式。工具會依停頓切句、核對每句的長度與語速，對不上就拒絕，不會默默貼錯標籤：
   ```sh
   python3 Tools/prepare_watch_tune_set.py --session part1.m4a --session part2.m4a ... \
     --out .build/watch-work/tune-human        # 或 --clips 資料夾/
   ```
   聽幾個切好的檔，確認標籤沒有錯位。
3. 用上面第 3 步的指令，加 `--set .build/watch-work/tune-human/dev.tsv --audio-dir .build/watch-work/tune-human --write` 調參。
4. 封存 build 18，再跑 `python3 Tools/verify_store_build.py <xcarchive> --model-budget 2700000000 --build-number 18`。

錄音只留在這台 Mac 的 `.build/`，不會打包進 App，也不會上傳。語言模型清單只記錄整體 CER 與資料夾名稱。

## 傳回 iPhone 與 BlackBear 校正

錶上每段聽寫以 WatchConnectivity 的 `transferFile` 背景傳送。10.5 秒以內用第 1 版封包：metadata 包含唯一編號、錶上文字、greedy 文字、解碼方式、分段時間戳與原音 SHA-256（`Core/WatchPacket.swift`，兩端共用）。更長的用第 2 版（`blackbear.watch/2`）：metadata 只留編號、時間、長度、解碼方式和 SHA-256，逐字稿與分段改放在 WAV 尾端的 `bbtx` chunk（播放器會略過），SHA-256 涵蓋整個檔案；iPhone 讀出後存成不含該 chunk 的一般 WAV。舊版 iPhone App 不認得第 2 版，會一直排隊，等 iPhone 更新後才匯入。iPhone 收件後先移到暫存區，驗證校驗碼，再以同一個編號建立錄音，所以重送不會重複匯入。保存後回傳確認，錶上收到確認才刪原音。錶上排隊上限 30 段，畫面會顯示排隊、已存到 iPhone 或失敗重送。

手機開啟這段錄音時會標示「來自 Apple Watch 的草稿」。裝好完整版 BlackBear 模型後，可按「用 BlackBear 校正手錶草稿」：每段（最多 6.4 秒）連同錶上草稿交給 BlackBear-ASR 的校正任務。結果先在預覽裡逐段對照並可回聽，按「採用修正」才寫入，而且仍可還原上一版。

## 測試

- 邏輯與 fuzz（不需模擬器）：`Tools/run_local_qa.sh --logic-only`。其中的 Python 測試需要 `numpy` 和 `torch`；改了串流排程就重產幾何對照檔：`python Tools/flash_stream.py --write-fixture Tests/flash_stream_geometry.json`。設定 `BLACKBEAR_WATCH_LM=.build/WatchLM/FlashLM.bin` 和 `BLACKBEAR_WATCH_PARITY=…/parity.json` 後，會加跑 Swift 與 Python 的逐 token 對照，並對損壞的語言模型檔做 fuzz。`BLACKBEAR_FUZZ_SEED`、`BLACKBEAR_FUZZ_ROUNDS` 可重現或加長測試。
- UI 與 monkey（需要配對的模擬器）：`Tools/run_local_qa.sh <iPhone UDID> <Watch UDID>`。iPhone 端 `MonkeyUITests` 會用固定種子隨機操作 300 步，檢查 App 不閃退、每步 3 秒內穩定，並量測 800 段逐字稿的開啟與捲動。錶上 `WatchUITests` 用 `BLACKBEAR_WATCH_UI_FIXTURE` 指定的音檔代替麥克風，確認走的是 CTC＋3-gram，也確認排入傳給 iPhone 的佇列，再跑錶上 monkey。重跑某個種子時，在 xcodebuild 前加上 `TEST_RUNNER_MONKEY_SEED=<種子>`。

## 長錄還沒做完的部分

- **實機驗收**：錶上長錄與辨識已完成（見「長時間聽寫」）。還要在實機錄 30 分鐘和 60 分鐘，量耗電、溫度與落後秒數，再決定要不要放寬 2 小時上限（`FlashWatchEngine.maxSeconds`，iPhone 端 `WatchPacket.maxDuration`）。
- **傳送**：第 2 版封包一次傳整個檔案；1 小時約 165 MB，只靠藍牙可能要很久。實測太慢再改成分段傳送。
