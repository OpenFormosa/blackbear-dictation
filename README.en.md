# BlackBear Dictation (黑熊聽寫)

BlackBear Dictation is a fully offline dictation app for iPhone and Apple Watch. Recording, live captions and transcripts are all computed on the device; audio never leaves it. Speech recognition uses only the open [BlackBear-ASR](https://github.com/OpenFormosa/blackbear-asr) and [BlackBear-Flash-ASR](https://github.com/OpenFormosa/blackbear-flash-asr) models, with no Apple Speech and no cloud fallback.

<p align="center"><a href="README.md">繁體中文</a> · <b>English</b></p>

The App Store version is published by an independent developer under a personal account. It is free, with no ads or in-app purchases. This repository is its source code under Apache 2.0. OpenFormosa provides the models and does not operate the app.

## What is inside

- **iPhone**: a 220M-parameter streaming acoustic encoder in Core ML plus the Barbet decoder in MLX Swift. Taiwanese Mandarin, Mandarin–English code-switching, and Taiwanese to Mandarin subtitles. Export to TXT, SRT, VTT and JSON.
- **Apple Watch**: BlackBear-Flash runs on the Neural Engine every 640 ms, decoded with CTC prefix beam search and a token 3-gram LM. Recordings up to 2 hours continue with the wrist down, then sync to the iPhone for correction by the full model.

## Build

1. Open `BlackBearLocal.xcodeproj` in Xcode 27 and run `Tools/bootstrap_native.sh` once.
2. Pick your own signing team and replace the bundle ID `com.example.blackbearlocal`. No certificates, profiles or App Store Connect keys are included.
3. Model weights are not in this repository. Request them on Hugging Face ([OpenFormosa/blackbear-asr](https://huggingface.co/OpenFormosa/blackbear-asr); approval is automatic), then follow [NATIVE.md](NATIVE.md) and [WATCH.md](WATCH.md) (in Traditional Chinese).
4. `Tools/check.sh` builds without models; UI tests use simulator-only demo data.

## License

Code: Apache 2.0 ([LICENSE](LICENSE)). Models: Apache 2.0, see each model card. Dependencies: MLX Swift (MIT), swift-numerics (Apache 2.0).
