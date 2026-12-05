# Hybrid Sim Studio v0.1

CPU と GPU を両方使う、GUI 完結型の 2D シミュレーションソフトです。
コマンドライン引数は不要で、起動したら画面の中だけで操作できます。

- **Wave 波動モジュール**: 2D 波動方程式。クリックで波を起こし、壁を描いて反射・回折を見る。連続発振源（音響プレビュー）と、1 点だけ GPU から読み戻すプローブ＋履歴グラフ付き。
- **Fluid 流体モジュール**: 安定流体（stable fluid）の煙シミュレーション。ドラッグで煙と力を注入。発散計算＋圧力 Jacobi 反復（20 回）＋勾配差し引き。

計算本体は GPU（wgpu Compute Shader / WGSL）、UI・障害物の管理・統計・プローブ解析は CPU（Rust）が担当するハイブリッド構成です。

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
| Play / Pause / Step / Reset | 左パネル |
| グリッド解像度 | 128 / 256 / 512 から選択（切替でリセット） |
| ブラシ「注入」+ 左ドラッグ | Wave: パルス注入 / Fluid: 煙と力を注入 |
| ブラシ「壁」「壁消去」+ 左ドラッグ | 障害物を描く / 消す（CPU で管理し GPU へ転送） |
| ブラシ「プローブ」+ 左クリック | Wave の読み戻し位置を置く |
| スライダー | 減衰・波速・発振周波数・煙の減衰・粘性・注入半径など |

## 構成

- `src/main.rs` — エントリ（Windows でコンソール窓を出さない設定）
- `src/app.rs` — ウィンドウ、egui パネル、描画、プローブ読み戻し、統計
- `src/wave.rs` / `src/fluid.rs` — GPU シミュレーション本体
- `src/shaders/*.wgsl` — Compute Shader 群
- `DESIGN.md` — 設計、CPU/GPU 分担、ロードマップ

## 注意

- v0.1 は開発環境（Linux VM）で `cargo check` 通過と、全 WGSL シェーダの naga 検証テスト（`cargo test --test shader_validation`、1 passed）を確認済みです。実機（Windows + 実 GPU）での描画動作は未検証です。
- Fluid の「粘性」は厳密な粘性項ではなく、速度の散逸（dissipation）で代用しています（UI にも明記）。
