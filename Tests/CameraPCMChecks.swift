import AVFoundation
import Foundation

/// Local sample-buffer coverage. No microphone permission, user media or network.
@main struct CameraPCMChecks {
    static func main() throws {
        let rate = 48_000.0
        let history = CameraPCMHistory()
        let format = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: rate,
                                   channels: 2, interleaved: true)!
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 480)!
        buffer.frameLength = 480
        let channels = buffer.int16ChannelData!
        for frame in 0..<480 {
            channels[0][frame * buffer.stride] = 16_384
            channels[0][frame * buffer.stride + 1] = 8_192
        }
        guard let description = CMAudioFormatDescriptionGetStreamBasicDescription(format.formatDescription) else {
            fatalError("PCM format description missing")
        }
        precondition(description.pointee.mSampleRate == rate)
        history.append(buffer)
        let downmix = history.snapshot(from: 0, to: 0.01)!
        precondition(downmix.0.count == 480 && downmix.1 == rate)
        precondition(downmix.0.allSatisfy { abs($0 - 0.375) < 0.00001 })
        for _ in 1..<1_405 { history.append(buffer) } // >13 seconds, oldest audio rotates.
        precondition(history.duration == 14.05)
        precondition(history.snapshot(from: 0, to: 0.01) == nil)
        precondition(history.snapshot(from: 14.04, to: 14.05)?.0.count == 480)

        let floatHistory = CameraPCMHistory()
        let floatFormat = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2)!
        let floatBuffer = AVAudioPCMBuffer(pcmFormat: floatFormat, frameCapacity: 480)!
        floatBuffer.frameLength = 480
        for frame in 0..<480 {
            floatBuffer.floatChannelData![0][frame] = 0.25
            floatBuffer.floatChannelData![1][frame] = -0.25
        }
        floatHistory.append(floatBuffer)
        precondition(floatHistory.snapshot(from: 0, to: 0.01)?.0.allSatisfy { $0 == 0 } == true)
        let playable = NSError(domain: AVFoundationErrorDomain, code: AVError.Code.maximumDurationReached.rawValue,
                               userInfo: [AVErrorRecordingSuccessfullyFinishedKey: true])
        let disk = NSError(domain: AVFoundationErrorDomain, code: AVError.Code.diskFull.rawValue)
        let busy = NSError(domain: AVFoundationErrorDomain, code: AVError.Code.deviceAlreadyUsedByAnotherSession.rawValue)
        precondition(CameraCaptureError.movieWasSaved(nil))
        precondition(CameraCaptureError.movieWasSaved(playable))
        precondition(!CameraCaptureError.movieWasSaved(disk))
        precondition(CameraCaptureError.startFailure(disk) == .diskFull)
        precondition(CameraCaptureError.startFailure(busy) == .cameraBusy)
        precondition(CameraCaptureError.startFailure(nil) == .startFailed)
        let interruption = NSError(domain: AVFoundationErrorDomain, code: -11818)
        precondition(CameraCaptureError.finishMessage(interruption, usableVideo: false, hasAudio: false).contains("相機代碼 -11818"))
        precondition(CameraCaptureError.finishMessage(interruption, usableVideo: true, hasAudio: true).contains("已將可播放的片段"))
        precondition(!CameraCaptureError.finishMessage(disk, usableVideo: false, hasAudio: false).contains("已將"))
        precondition(CameraCaptureError.finishMessage(nil, usableVideo: true, hasAudio: false).contains("沒有收到麥克風聲音"))

        // The first route can switch from the lower microphone to the camera microphone.
        precondition(CameraInputChange.resolve(required: nil, actual: "camera-mic") == .keepRecording)
        precondition(CameraInputChange.resolve(required: nil, actual: nil) == .wait)
        precondition(CameraInputChange.resolve(required: "usb", actual: "usb") == .keepRecording)
        precondition(CameraInputChange.resolve(required: "usb", actual: "camera-mic") == .finishRecording)
        precondition(CameraInputChange.resolve(required: "usb", actual: nil) == .finishRecording)
        print("PASS: camera PCM, microphone changes and movie error handling")
    }
}
