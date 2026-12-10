import Foundation

enum LocalAudioError: LocalizedError {
    case denied, unreadable, busy, noAudio, noDraft
    var errorDescription: String? {
        switch self {
        case .denied: return "請在「設定」允許黑熊聽寫使用麥克風，才能錄音。"
        case .unreadable: return "無法讀取這個音檔或影片的聲音。"
        case .busy: return "已有一項錄音或轉錄正在進行。"
        case .noAudio: return "找不到原始錄音。"
        case .noDraft: return "找不到可匯出的逐字稿。"
        }
    }
}

