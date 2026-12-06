# Hybrid Sim Studio v0.2.3

CPU と GPU を両方使う、GUI 完結型の 2D シミュレーションソフトです。
コマンドライン引数は不要で、起動したら画面の中だけで操作できます。

- **Wave 波動モジュール**: 2D 波動方程式。クリックで波を起こし、壁を描いて反射・回折を見る。連続発振源（音響プレビュー）とプローブ＋履歴グラフ付き（GPU 時は 1 点読み戻し、CPU 時は配列から直接取得）。
- **Fluid 流体モジュール**: 安定流体（stable fluid）の煙シミュレーション。ドラッグで煙と力を注入。発散計算＋圧力 Jacobi 反復（20 回）＋勾配差し引き。

## 計算バックエンド (v0.2 で追加)

左パネルで **Auto / GPU / CPU** を切り替えられます。現在の実効バックエンドはパネルに表示されます（例: `Backend: GPU (アダプタ名)` / `Backend: CPU (Rayon, N threads)`）。

| モード | 動作 |
|---|---|
| Auto | GPU（HighPerformance アダプタ）があれば GPU、無ければ CPU |
| GPU | wgpu Compute Shader (WGSL) で計算 |
| CPU | Rust + Rayon 並列の CPU ソルバーで計算し、結果をテクスチャへ転送して表示 |

- **GPU が無い PC**: 起動時にソフトウェアアダプタ（Windows の WARP 等）へフォールバックしてウィンドウを開き、シミュレーションは CPU で動きます。ソフトウェアアダプタすら無い場合のみ起動できません。
- **バックエンド切替時の注意**: GPU と CPU の間で状態は引き継がれず、切替時に現在のシミュレーションはリセットされます。
- **CPU モードの推奨グリッド**: 128 または 256 推奨です。512 は CPU では重くなります。

## Windows での実行方法

Rust が入っている PC で:

```
cargo run --release
```

リリースビルドではコンソール窓は出ません（`windows_subsystem = "windows"` 設定済み）。
exe だけ欲しい場合は `cargo build --release` で `target/release/hybrid-sim-studio.exe` ができます。

## 操作

左パネルがすべて GUI です。CLI 操作はありません。

| 操作 | 動作 |
|---|---|
| モジュール切替 (Wave / Fluid) | 左パネル上部 |
| 計算バックエンド (Auto / GPU / CPU) | 左パネル上部（切替でリセット） |
| Play / Pause / Step / Reset | 左パネル |
| グリッド解像度 | 128 / 256 / 512 から選択（切替でリセット） |
| ブラシ「注入」+ 左ドラッグ | Wave: パルス注入 / Fluid: 煙と力を注入 |
| ブラシ「壁」「壁消去」+ 左ドラッグ | 障害物を描く / 消す（CPU で管理し、GPU/CPU ソルバーへ反映） |
| ブラシ「プローブ」+ 左クリック | Wave のプローブ位置を置く |
| スライダー | 減衰・波速・発振周波数・煙の減衰・粘性・注入半径など |

## トラブルシューティング

**白い画面が出て落ちる / 起動しない場合**

v0.2.1 から、起動の各段階とエラーがログファイル `hybrid-sim-studio.log` に記録されるようになりました（リリース版はコンソールが無いため、原因はこのログでしか分かりません）。

- ログの場所: exe と同じフォルダ。そこに書けない場合は一時フォルダ（`%TEMP%\hybrid-sim-studio.log`）
- ログには、検出された GPU アダプタの一覧（名前・種別・バックエンド Dx12/Vulkan/Gl）、選ばれたアダプタ、デバイス作成の成否、サーフェス形式、GPU 初期化の成否、panic の内容と場所が記録されます
- 落ちる場合は、この `hybrid-sim-studio.log` の中身を送ってください

v0.2.3: 日本語 UI がすべて □（豆腐）になっていた問題を修正しました。egui の標準フォントには日本語グリフが無いため、起動時に OS のシステムフォント（Windows は MS ゴシック / メイリオ / 游ゴシック、Linux は Noto Sans CJK、macOS はヒラギノ）を読み込んで優先フォントに設定します。フォントは同梱しないので exe のサイズは変わりません。読み込んだフォントのパスはログに記録されます。

v0.2.2: 初回フレームで必ず落ちていた egui 描画の不具合を修正しました（`Renderer::render` の前に `update_buffers` を呼ぶよう変更し、`pixels_per_point` をテッセレーション値に統一）。v0.2.0 / v0.2.1 を使っていた場合は v0.2.2 に更新してください。

また v0.2.1 では起動処理自体も防御的にしました: デバイス作成に失敗したら次のアダプタを試す、GPU 初期化に失敗したら CPU モードで起動を続ける、要求 limits を控えめな downlevel 既定にする、などです。GPU 初期化エラー時はパネルに赤字で表示され、CPU モードはそのまま使えます。

## 構成

- `src/main.rs` — エントリ（Windows でコンソール窓を出さない設定）
- `src/log.rs` — std のみのファイルロガー（`hybrid-sim-studio.log`、panic フック含む）
- `src/app.rs` — ウィンドウ、egui パネル、描画、バックエンド切替、プローブ、統計
- `src/wave.rs` / `src/fluid.rs` — GPU シミュレーション本体
- `src/cpu.rs` — CPU ソルバー（Wave / Fluid、Rayon 並列、GPU 版と同じ方程式）
- `src/shaders/*.wgsl` — Compute Shader 群
- `DESIGN.md` — 設計、CPU/GPU 分担、ロードマップ

## 注意

- v0.2 は開発環境（Linux VM）で `cargo check`（警告 0）と `cargo test`（CPU ソルバーの単体テスト 3 件＋WGSL 検証 1 件、全 passed）を確認済みです。実機（Windows + 実 GPU / GPU 無し PC）での描画・フォールバック動作は未検証です。
- Fluid の「粘性」は厳密な粘性項ではなく、速度の散逸（dissipation）で代用しています（GPU/CPU 両方、UI にも明記）。
