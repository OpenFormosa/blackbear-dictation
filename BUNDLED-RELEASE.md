# 黑熊聽寫 v0.7 候選：App 自帶 BlackBear

**v0.7 的一般發行版必須把模型一起簽進 App**。成功安裝後，不用另外下載或匯入，不需要網路就可以開始 BlackBear 辨識。沒有 Apple Speech 備援。0.6 的續轉／局部匯出／回聽程式保留。這是原始碼與封裝工具，未將任何模型權重搬到雲端，也不是已簽署的安裝包。

## App 裡只帶什麼

- 一份預編譯的 `BlackBearEncoder.mlmodelc`。
- 一份 Barbet `model.safetensors`，外加必要的 `config.json`、Pangolin tokenizer、模型目錄與適用的原始授權文件。
- Xcode 簽署前核對檔案清單、大小和整檔 SHA-256。缺模型或混入不合格的實驗權重時，Release 不予編譯。App 從簽署後的資源目錄直接讀模型；不需先解包複製至資料區，也不需在首次啟動重新編譯編碼器。
- 不打包原始 `.mlpackage`、權重 ZIP、測試音檔或兩套模型。「引擎與隱私」顯示內建模型大小。由舊版升級會保留原有副本，以便已開始的稿件續轉；確認後可手動只清除舊模型，不會移除錄音或逐字稿。

## 大小定義與目標

- 工程門檻預設 **1.50 GB（十進位）的模型資料**。這是 build budget，不是測量值，也不是 App Store 的下載數字。若現有完整品質基線較大，可在私人驗證明確調高上限；不要把覆寫當小型版已達標。
- 同時記三件事：`.app` 未壓縮資源總量、實際簽署 IPA 位元組、Xcode 的各裝置下載和安裝大小報告。[Apple App Thinning 大小說明](https://developer.apple.com/documentation/Xcode/reducing-your-app-s-size)。不要把 IPA 檔案大小當成用戶在 App Store 看見的每裝置大小。
- 量化先比較上一版同機結果。沿用 `OPTIMIZATION.md` 的 FFN W4／tied W8 和編碼器 W8／LUT6 實驗，不因為檔案變小就切成預設。兩份真機 benchmark 必須有同一台裝置、同一批音檔和提示指紋；量化包資格綁所測的成品指紋。品質門檻不是權重再散布許可，公開發布前仍需獨立確認實際授權。

## 在已連線的 Mac 建立私人測試包

```sh
Tools/bootstrap_native.sh
# 將 PACK 指到本機已授權、含 LICENSE 的 BlackBear pack。
python3 Tools/package_embedded_model.py stage --source "$PACK" \
  --out "$PWD/.build/EmbeddedBlackBear" --model-budget 2700000000

xcodebuild -project BlackBearLocal.xcodeproj -scheme BlackBearLocal \
  -destination 'generic/platform=iOS' -configuration Debug -derivedDataPath "$PWD/.build/bundled" \
  BLACKBEAR_EMBED_PACK="$PWD/.build/EmbeddedBlackBear" BLACKBEAR_MODEL_BUDGET_BYTES=2700000000 \
  DEVELOPMENT_TEAM=你的既有開發團隊 build
python3 Tools/package_embedded_model.py measure \
  "$PWD/.build/bundled/Build/Products/Debug-iphoneos/BlackBearLocal.app"
```

已預編譯的 iOS `.mlmodelc` 可以透過 `--compiled-encoder` 傳入，但須確認它與同一份聲學 checkpoint 相符。Debug 若不指定 `BLACKBEAR_EMBED_PACK`，仍允許現有手動匯入邏輯，方便小型 UI 模擬器測試；不要把這種組建發給一般使用者。Xcode 模型封裝階段只寫當次產品資源目錄且需要讀開發者指定的本機模型路徑，不在 runtime 執行。

## 小型候選變成 release pack

1. 在 Mac 製作同一權重的單一候選，使用 `stage --dev-candidate` 產出帶指紋的資料夾。Debug 可從 App bundle 或獨立本機 QA pack 測。
2. 在同一實體 iPhone 執行兩份短測試；以 `Tools/compare_phone_benchmark.py` 對照，至少 20 筆暖機樣本，核對首字延遲／整段 P95、台語／華語分項 CER 與有無關鍵詞。再做 45 分鐘錄音、固定溫度續跑及鎖屏／中斷復原。實測沒有改善就留原品質，另找體積更小的候選。
3. 只有門檻通過的真機比較報告，才能執行 `python3 Tools/package_embedded_model.py qualify <候選資料夾> <比較報告.json>`。指紋必須和當初測試的一模一樣；更新證明不重編 Core ML 或更換任何權重。
4. 驗證 Xcode 正式封裝（不等於送出審查）：在 archive 命令帶入 `BLACKBEAR_EMBED_PACK`，然後對 `.xcarchive` 與匯出 `.ipa` 跑 `measure`。如需每裝置大小，以 App Thinning Size Report 為準。
5. 用不碰現有錄音的乾淨開發安裝（可用不同 bundle ID）在飛航模式下檢驗：首次開啟顯示「BlackBear 已內建」，不匯入外部模型；用合成音轉錄、查正反關鍵詞、查 App 資料區沒有另一份權重。再對既有安裝做保留資料的升級測試。

## 目前已驗證

雲端 11 個 Python 測試皆通過，包含呼叫實際封裝腳本，驗證模型白名單、SHA-256 錯誤、大小門檻、實驗權重資格與模擬 IPA 內無第二份模型。使用的是**合成封裝測試資料**，不是實際 BlackBear 模型或簽署 IPA。Mac 未連線，不能宣稱 Xcode 已編譯或 iPhone 已通過離線安裝。

### 0.7 校稿補充

- 轉錄與單段重轉都能套用本機常用詞表。最多十個詞，合併同名及全形／半形變體；既有稿件和已保存的續轉提示不被改寫。
- 編輯稿件時能單獨重轉 6.4 秒內的選定段落。BlackBear 結果先只顯示候選，採用只填入編輯框，按儲存才會更新稿件；其他段落與原音不動。這仍是段落級時間，不宣稱一句一詞的對齊。
- `Tools/build_bundled_dev.sh` 可在 Mac 用已授權來源、既有開發 Team 及可用的獨立 QA App ID，簽出私人測試用的 App 和 IPA，並產生實際位元組報告。需先跑 `Tools/bootstrap_native.sh`；腳本不直接安裝、不申請新簽章權益、不上傳或送審。打包結果仍要真機確認，IPA 壓縮大小不等於 App Store 下載估算。
