# 黑熊聽寫 0.5 候選：量化、端上效能與模型安裝

這是候選程式與驗收套件，**不是已在 iPhone 通過的權重發布**。維持「音訊 → 自有 BlackBear Core ML 聲學編碼器 → 自有 Barbet MLX Swift 解碼器」，沒有 Apple Speech，也沒有雲端辨識。已發布／已安裝的舊版與 int8 模型不會被本套件自動覆蓋。

## 設計與取捨

| 層 | 保守基線 | 候選 |
| --- | --- | --- |
| Barbet | 現有 affine int8 線性層，tied embedding／輸出矩陣維持浮點 | FFN gate/up/down 用群組 affine W4，attention、Mamba 投影保留既有位寬與係數；可另測 tied W8。不量化 SSM recurrence、norm 或 bias，優先使用同 checkpoint 的浮點權重產出候選；若只有現有 ASRX，工具會明示 INT8 → INT4 二次量化。 |
| Tied W8 | 浮點查表及 logits | 詞嵌入先 gather 壓縮 rows，只解碼所用的列；logits 直接走 MLX `quantizedMM`。解碼器依已驗證的張量維度辨識位寬，不將全模型轉浮點。 |
| Core ML | 現有 FP32 encoder/bridge、6.4 秒固定窗 | 優先 INT8 per-channel 壓縮或 6-bit palette，只選大型 conv／linear。兩者是 weight-only，未更換 activation precision，也不當成 ANE 保證。保留原始端上運算路徑，另外測 `all` 與 `cpu+ane`、`cpu+gpu`。 |
| 推論路徑 | 每層建 RoPE／遮罩、每窗配置聲學輸入 | RoPE／遮罩每步共享；只對最後一列做最終 RMSNorm；重用 Core ML 音訊 buffer、清除短窗口殘留；tokenized prompt 的 RAM 快取上限 32。這些設計不改推論任務或模型，仍須跑逐 token parity。 |
| 安裝 | 手動選資料夾、首次推論時編譯 | 發行版可內嵌下載目錄，使用 Wi-Fi/資料網路拉取固定小分段，暫停或下次開啟從上個完整段續傳，校驗分段及整檔 SHA-256；模型編譯、I/O 及 tokenizer 基本驗證後才替換，檔案匯入仍保留。未設定合法可用的 HTTPS 發行目錄時，下載按鈕不出現。 |

參考 [Core ML weight quantization](https://apple.github.io/coremltools/docs-guides/source/opt-quantization-perf.html)、[palettization](https://apple.github.io/coremltools/docs-guides/source/opt-palettization-perf.html)、[MLX Swift](https://github.com/ml-explore/mlx-swift/)、[MLX Swift LM 的 packed quantizedMM](https://github.com/ml-explore/mlx-swift-lm/blob/main/Libraries/MLXLLM/Models/GLM4MOELite.swift)、[whisper.cpp 的 Core ML encoder](https://github.com/ggml-org/whisper.cpp#core-ml-support) 和 [Argmax WhisperKit](https://github.com/argmaxinc/argmax-oss-swift)。借用「壓縮與端上 profile 分開決策」和 encoder／decoder 分別配置，不使用這些專案的語音模型。下載借鑑 [Apple 的可恢復檔案傳輸](https://developer.apple.com/videos/play/wwdc2023/10006/)；BlackBear 目前使用 immutable shards 檢查點，而不是承諾 app 在背景持續下載。

## 在原 Mac 產出兩階段候選

在既有開發資料中辨認已授權的 ASRX 與 golden folders，避免將候選寫到正式 pack 名稱。

```sh
python3 Tools/quantize_native_decoder.py --input "$ASRX/barbet_mlx" --out .build/barbet-ffn4
python3 Tools/quantize_native_decoder.py --input "$ASRX/barbet_mlx" --out .build/barbet-ffn4-head8 --quantize-tied-head
# 若有同 checkpoint 且 key 相同的完整 precision safetensors，追加 --float-reference 路徑。
python3 Tools/compress_native_encoder.py --input .build/BlackBearEncoder.mlpackage --out .build/BlackBearEncoder-w8.mlpackage
# 改傳 --method lut6 可建立 palette 候選，先不要把兩個實驗疊在一起。
python3 Tools/stage_native_pack.py --encoder .build/BlackBearEncoder.mlpackage \
  --decoder .build/barbet-ffn4 --source-asrx "$ASRX" --reference "$REFERENCE/native-reference.json" \
  --out .build/BlackBearNative-ffn4 --experimental
```

同一份 acoustic golden tensors 跑 NativeVerifier：基線應跟 0.4 的 raw tokens / text 一致，再跑 `NativeVerifier decoder-folder reference-folder --profile-json`。Encoder 另用 `check_coreml_encoder.py` 做 FP32 基線核對；壓縮版應另看 on-device 任務結果，不能套用原先 FP32 的極嚴張量公差當作唯一指標。所有命令都不上傳權重。

## iPhone 驗收

1. 用同 iOS 版本、同一台手機、固定錄音／提示詞及等量跑數。先跑原始 pack 和新 runtime，再分別跑只改 decoder、只改 encoder；最後才測組合。不要把 .mlmodelc 預編譯與首次編譯混在冷啟動計時。
2. Debug build 可把同意測試的 6.4 秒以下 WAV、pack 目錄與 `plan.json` 放在 App Documents 的 `BlackBearBenchmark`。透過 `--blackbear-benchmark` 啟動；讀取 `result.json` 時必須核對 `id`、`appBuild`、`complete`。只寫本機，不用真實私人錄音；建議附 `zh/…`、`nan/…`、`mixed/…`，並用 `strict/…` 測已出現和未出現的關鍵詞等必須精確的輸出。範例見下。計時含聲學、prefill、首 token、整次與 RTF，磁碟資料讀取與 PCM 正規化在此計時之外。用 Instruments 另外記 peak resident memory、Metal、能耗；`cpu+ane` 配置只表示允許該路徑，不是 ANE 實際覆蓋率。
3. `python3 Tools/compare_phone_benchmark.py baseline.json candidate.json` 預設要求至少 20 筆暖機樣本、各語種 CER 不多於 +1 個百分點、關鍵條件全部答對，整段與首 token P95 不可慢逾 5%。保留原始輸出並人工檢查混講／台灣專名、短停頓、音樂和胡亂加字；短樣本通過不能取代正式驗收。
4. 用同一環境比較 45 分鐘真機麥克風流式場景：延遲分位數、掉段、音檔長度、來電與鎖屏行為、溫升與電量；同時做飛航模式推論、可重試安裝、中途暫停再開啟與檔案校驗故障測試。首次安裝與推論分開，不能用合成 prefix 測試代替。

```json
{
  "runID": "ffn4-all-001",
  "pack": "test-ffn4",
  "compute": "all",
  "repetitions": 3,
  "cases": [
    {"id":"zh/station","wav":"station.wav","task":"asr_zh","prompt":"請將這段語音逐字轉寫成文字。","expected":"今天在臺北車站集合。"},
    {"id":"strict/absent","wav":"station.wav","task":"qa_speech","prompt":"這段音訊有沒有提到「高雄市」？","expected":"沒有"}
  ]
}
```

## 模型下載發行（未發布）

用 `Tools/prepare_phone_download.py --model … --out … --base-url https://你的核准模型主機/固定版本/shards/ --release …` 拆分。人工將只讀 shards 放到獲准主機，將生成的 `BlackBearDownload.json` 放入 `App/` 後重跑 `Tools/bootstrap_native.sh`。SHA-256 目錄隨簽署 App，不由外站即時覆寫；不要加帳密或私密 token。對候選需顯式 `--allow-candidate` 做內部 QA，不要把候選當已核准成品。這套操作目前沒有上傳或公開任何權重。

## 已執行的檢查

Linux 上 7 個 Python 測試通過，涵蓋 4／8-bit packing、低位順序、保留未選 tensor、分段重組雜湊、候選發行保護以及品質門檻。這不代表真實 BlackBear 權重已轉出，也不代表 Xcode、Swift runtime、裝置上的下載、溫度、裝置速度或 45 分鐘驗收已通過。
