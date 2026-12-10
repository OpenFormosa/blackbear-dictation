# 黑熊聽寫｜繁中商店文案草稿

名稱：黑熊聽寫  
副標題：台灣語音的離線逐字稿與字幕  
價格：免費（沒有 App 內購買或訂閱）  
主要類別：生產力工具  
年齡分級：問卷全部選「無」，預期為 4+  
關鍵字候選：台語,逐字稿,錄音,字幕,訪談,採訪,語音轉文字,中英混講,人名,離線,手錶,課堂,會議  
宣傳文字候選：錄音、錄影和 Apple Watch 聽寫都在裝置上辨識。台灣華語、中英混講與台語字幕，不用註冊，沒有廣告。

名稱、副標題和關鍵字不要放價格或「免費」字樣，價格由 App Store 自動顯示。

## 描述

用 iPhone 錄下訪談、課堂或會議，在裝置上產生逐字稿。錄影時可在畫面下方顯示即時字幕，或切換成按時間排列的逐字稿。BlackBear 模型隨 App 一起安裝；不用註冊，不用把原音傳到辨識伺服器，也不含廣告、訂閱或 App 內購買。

- 台灣華語與中英混講可選模式，台語可轉成繁體華語字幕。台語模式不是台羅或台語漢字逐字稿。
- 錄音前可保存人名、地名或英文術語供校稿。逐字稿可回聽、修改，也能用指定詞重聽單一片段再比對。
- 沒有逐字稿也能用「在原音找關鍵字」查指定時間範圍，回到候選片段確認。有噪音或人聲重疊時，請以原音為準。
- 可回放影片並顯示字幕。影片原檔不燒字幕，可單獨分享原檔或匯出 SRT；正式逐字稿也支援 TXT、VTT 和 JSON。暫停轉錄會保留已完成的段落。
- Apple Watch：按下開始就一直錄到你按停止（最長 2 小時），放下手腕也繼續錄；邊說邊在錶上離線出字，再傳回 iPhone。iPhone 上可用完整版 BlackBear 校正，先預覽再決定是否採用。
- 即時字幕是前景錄音與錄影時的預覽，不是通話錄音，也不在其他 App 上顯示。遇到重要精確內容請人工回聽。

上述行銷文字是候選稿，正式使用前須逐項真機驗證。勿加未測延遲、準確率、逐字對齊或醫療／無障礙保證。

## 截圖

`AppStore/screenshots/` 裡的截圖是在 iOS 27／watchOS 27 模擬器用示範資料拍的。iPhone 狀態列固定為 9:41、滿電、Wi-Fi；watchOS 模擬器不能改狀態列，手錶顯示拍攝當下的時間。重新產生：先建置 Debug 模擬器版，再執行 `Tools/store_screenshots.sh`。

iPhone 6.9 吋（1320×2868，App Store Connect 必填的 iPhone 尺寸）：

1. 首頁：即時聽寫、錄影＋字幕、匯入檔案與錄音清單（含一筆 Apple Watch 錄音）。
2. 即時聽寫：錄音時同步出字幕，中英混講保留英文詞。
3. 逐字稿：時間戳回聽、發言人、待校對標記。
4. 校對一段：回聽這一段、標為待校對、用指定詞重聽。
5. 分享與匯出：TXT、SRT、VTT、JSON 和原始音檔。

Apple Watch（46 mm，416×496）：用 `Tools/store_screenshots.sh` 重新產生，本 repo 不附。

上傳前請逐張再看一次。之後若改用實機截圖，保持相同順序即可。避免私人名單、第三方 logo、虛構的測試數字。

## App Review Notes（英文草稿）

黑熊聽寫 (BlackBear Dictation) is a free, offline transcription and captioning app for Taiwanese Mandarin, Mandarin–English mixed speech, and Taiwanese (shown as Mandarin subtitles). All speech recognition runs on the device with the bundled BlackBear model. There is no account, login, server, ads, subscription, in-app purchase, additional model download or Apple Speech recognition. The interface is in Traditional Chinese; button names are quoted below.

iPhone
1. Record: tap “開始錄音” at the bottom, then “開始錄音” in the sheet, and allow microphone access. Speak for a few seconds and tap “停止並儲存”. On the recording page tap “開始轉錄”, then “開始” if the options sheet appears. Tap a time stamp to play back; tap text to edit.
2. Live captions: tap “即時聽寫”, then “開始錄音”. Captions appear while you speak. Tap “停止並儲存” to finish.
3. Video with captions: tap “錄影＋字幕”, then “開始錄影”, and allow camera and microphone access. Captions appear at the bottom of the preview. The original video is not burned in with subtitles.
4. Import: tap “匯入檔案” and choose an audio or video file.
5. Export: on a recording, tap the share button (“分享與匯出”) for TXT, SRT, VTT, JSON or the original media.
6. Audio keyword search: on a recording, open the “⋯” menu and choose “在原音找關鍵字”. Enter a word actually spoken in the clip and choose a short range. Candidates link to playback and do not modify the recording.

Apple Watch
1. Open 黑熊聽寫 on the paired Apple Watch and tap “開始聽寫”. Allow microphone access and speak. Recording continues until you tap “停止並辨識” (up to 2 hours). Recognition runs on the watch and the text appears there while you speak.
   The watch app uses the audio background mode only for this: a dictation the user started keeps recording after the wrist is lowered. The system microphone indicator stays visible while it records.
2. With the iPhone app installed, the recording is sent to the paired iPhone and appears in the list marked “Apple Watch”. Open it and tap “用 BlackBear 校正手錶草稿” to preview corrections; nothing changes until “採用修正” is tapped.

Everything above works in Airplane Mode once the app is installed.
