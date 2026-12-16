# Seed-VC for macOS

[Plachtaa/seed-vc](https://github.com/Plachtaa/seed-vc) をベースにした非公式の macOS 専用版です。Voe7 が 2026 年 12 月 14 日から 16 日にかけて Apple Silicon 向けに MPS の互換性を修正し、Metal による高速化とメモリ使用量の削減を行いました。改変版は [GNU GPL 第 3 版](LICENSE) で配布され、無保証です。

## セットアップ

Apple Silicon 搭載 Mac で arm64 版 Python 3.11 を使います。プロジェクトのルートで実行してください。

```bash
brew install python@3.11 ffmpeg
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

ターミナルに表示されるローカル URL を開き、変換元の音声と声質の参考にする音声を選びます。初回はモデルをダウンロードします。V1 の参考音声は先頭 25 秒までです。歌声の変換には F0 を有効にしてください。

| 用途 | コマンド |
| --- | --- |
| V1 と V2 を同時に表示 | `python app.py --enable-v1 --enable-v2` |
| ファイルを変換して `reconstructed/` に保存 | `python inference.py --source examples/source/yae_0.wav --target examples/reference/teio_0.wav` |
| リアルタイム変換 | `python real-time-gui.py --async-audio --audio-stats` |

MPS が使えない場合は CPU で実行します。Metal のカスタムカーネルを無効にするには `SEED_VC_METAL=0 python app.py` を実行してください。使用許可を得た音声のみを利用してください。

[詳しい使い方（中国語）](README.md) · [M1 ベンチマーク](APPLE_SILICON.md) · [原版の日本語ドキュメント](https://github.com/Plachtaa/seed-vc/blob/51383efd921027683c89e5348211d93ff12ac2a8/README-JA.md)
