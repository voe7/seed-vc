# Seed-VC for macOS

[Plachtaa/seed-vc](https://github.com/Plachtaa/seed-vc) をベースにした非公式の macOS 専用版です。Voe7 が 2026 年 12 月 14 日から 16 日にかけて Apple Silicon 向けに MPS の互換性を修正し、Metal による高速化とメモリ使用量の削減を行いました。改変版は [GNU GPL 第 3 版](LICENSE) で配布され、無保証です。

## セットアップ

Apple Silicon 搭載 Mac で arm64 版 Python 3.11 を使います。初めて使う場合はターミナルで以下を実行してください。

```bash
brew install python@3.11 ffmpeg
git clone https://github.com/voe7/seed-vc.git
cd seed-vc
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

ターミナルに表示されるローカル URL を開き、変換元の音声と声質の参考にする音声を選びます。初回はモデルをダウンロードします。V1 の参考音声は先頭 25 秒までです。歌声の変換には F0 を有効にしてください。

## 旧版からの更新

`git remote -v` で `origin` が `voe7/seed-vc` を指していることを確認し、リポジトリのルートで `main` ブランチを更新します。リモート名が `fork` の場合は、最初の行の `origin` を `fork` に置き換えてください。

```bash
git pull --ff-only origin main
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 起動方法

従来の WebUI は `app.py` に統合されました。既定では V1 が有効です。

| 用途 | コマンド |
| --- | --- |
| V1 の音声・歌声変換 | `python app.py` |
| V2 の声質・スタイル変換 | `python app.py --enable-v2` |
| V1 と V2 を同時に表示 | `python app.py --enable-v1 --enable-v2` |
| ファイルを変換して `reconstructed/` に保存 | `python inference.py --source examples/source/yae_0.wav --target examples/reference/teio_0.wav` |
| リアルタイム変換 | `python real-time-gui.py --async-audio --audio-stats` |

M1 でリアルタイム変換を試す場合は、拡散ステップ数を 5、ブロック長を 0.7 秒に設定してください。ファイル入力によるテストでは、音声区間の処理時間の 95 パーセンタイルは 44.1 kHz で 491 ミリ秒、48 kHz で 494 ミリ秒でした。マイクからスピーカーまでの遅延は未測定です。

MPS が使えない場合は CPU で実行します。Metal のカスタムカーネルを無効にするには `SEED_VC_METAL=0 python app.py` を実行してください。使用許可を得た音声のみを利用してください。

[詳しい使い方（中国語）](README.md) · [M1 ベンチマーク](APPLE_SILICON.md) · [原版の日本語ドキュメント](https://github.com/Plachtaa/seed-vc/blob/51383efd921027683c89e5348211d93ff12ac2a8/README-JA.md)
