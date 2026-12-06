# Hybrid Sim Studio — DESIGN

## 目的

CPU + GPU ハイブリッド計算を、GUI だけで完結して使える単体ソフトにする。
ファイル open やパラメータ指定を CLI に逃がさない。

## アーキテクチャ

```
[ egui パネル (CPU) ] --パラメータ/障害物マスク--> [ wgpu Compute (GPU) ]
        ^                                                    |
        |--- プローブ 1 セル読み戻し (15 step に 1 回) --------|
        |--- FPS / ステップ統計 (CPU) ------------------------|
[ 描画 ] GPU の storage texture をフルスクリーン quad でサンプリング表示
         (CPU へのコピーなし)
```

- 技術: Rust + wgpu 0.20 (WGSL Compute Shader) + egui 0.28 + winit 0.29
  + Rayon（CPU ソルバー、v0.2〜）
- グリッド: 128 / 256 / 512（デフォルト 256）、モジュール共通
- 表示: GPU モードでは計算シェーダが storage texture へ直接書き、描画パスがそれを表示。
  CPU モードでは CPU ソルバーが RGBA バッファを生成し `queue.write_texture` で
  同じ storage texture へ転送して表示（描画パス・egui は共通）。
  右側がシミュレーション領域、左 280pt が egui パネル（シェーダ側で分離）

## 計算バックエンド（v0.2〜）

パネルで Auto / GPU / CPU を選択（セッション内のみ保持）。

- **Auto**: HighPerformance アダプタが取れれば GPU。取れない場合は
  `force_fallback_adapter: true` でソフトウェアアダプタ（WARP 等）を取り直して
  ウィンドウを開き、計算は CPU。ソフトウェアアダプタも無い場合のみ、
  理由を明記したメッセージで終了する。
- **GPU**: 従来どおり WGSL Compute Shader。
- **CPU**: `src/cpu.rs` の Rayon 並列ソルバー。Wave / Fluid とも GPU 版と
  同じ方程式・同じパラメータ構造体 (`WaveParams` / `FluidParams`) を使う。
- バックエンド切替時は状態を引き継がず、現在のシミュレーションをリセットする
  （UI ツールチップと README に明記）。
- アダプタがソフトウェアかどうかは `DeviceType::Cpu` で判定する。

### CPU ソルバーの GPU 版との差異（意図的なもの）

- 計算式は f32 のまま 1 セル単位で同一。並列化だけが GPU ワークグループから
  Rayon の行チャンク反復に変わるため、セル内演算の丸め順序は変わらない。
- Wave のバッファローテーションは GPU の 3 バッファ bind group 切替を
  `mem::swap` 2 回で再現。Fluid の圧力 Jacobi も ping-pong は配列分割で再現し、
  偶数回反復で結果が pressure[0] に戻る性質も同一。
- 表示色: CPU 側で WGSL の色マッピングをそのまま実装し、0..1 にクランプして
  u8 化する（GPU は textureStore 時に rgba8unorm がクランプ）。
- CPU 版プローブは staging 読み戻し不要で配列から直接読む。

## CPU / GPU 分担（ハイブリッドの実体）

| 担当 | 内容 |
|---|---|
| GPU（GPU モード時） | 波動方程式の全セル更新、流体の移流・発散・圧力 Jacobi・勾配差し引き、表示テクスチャ生成 |
| CPU（常時） | egui UI、障害物のラスタライズとマスク管理（変更時のみソルバーへ反映）、マウス→グリッド座標変換、FPS/ステップ時間の統計、プローブ履歴グラフ、発振源の位相計算、煙の色相サイクル |
| CPU（CPU モード時） | 上記に加えシミュレーション本体（Rayon 並列ソルバー）、RGBA 生成とテクスチャ転送。GPU は表示のみ |

プローブ読み戻し（GPU モード）: 全面読み戻しは PCIe 転送で遅いので、Wave では
**1 セル分（4 バイト）だけ**を staging buffer 経由で 15 step に 1 回、
非同期（map_async）に読む。これで「リスナー位置の波形」をほぼゼロコストで得る。
CPU モードでは同じ履歴グラフを CPU 配列の直接読みで更新する。

## モジュール詳細

### Wave
- 3 本の field buffer を curr/prev/next でローテーション
- `next = (2*curr - prev + c^2 * laplacian) * damping`、障害物セルは 0
- 注入: ガウス型パルス。発振源: 位相を CPU で進め sin 値を uniform で渡す

### Fluid (stable fluid)
1. Splat（マウス力＋色つき煙）
2. 速度の自己移流（semi-Lagrangian、双線形補間、ping-pong）
3. 煙の移流（新しい速度場を使用）
4. 発散計算
5. 圧力 Jacobi 20 反復（偶数回なので結果は常に pressure[0] に戻る）
6. 勾配差し引き（非圧縮化）
7. 煙バッファ → 表示テクスチャ

既知の簡略化: 粘性は速度散逸で代用。渦度増強（vorticity confinement）なし。

## egui 描画順序（v0.2.2 修正）

v0.2.0/v0.2.1 は初回フレームで必ずクラッシュしていた: `egui_renderer.render()`
の前に `update_buffers()` を呼んでおらず、egui-wgpu 内部の
`index_buffer_slices.next().unwrap()` が None で panic した（実機ログで確定）。
フレーム描画は必ず `update_texture` → `update_buffers` → レンダーパス内で
`render` の順とし、`ScreenDescriptor.pixels_per_point` はテッセレーションに
使った `full_output.pixels_per_point` と一致させること。

### 日本語フォント（v0.2.3 修正）

egui の標準フォントには日本語グリフが無く、日本語 UI がすべて □（豆腐）に
なっていた。起動時に `install_japanese_font`（`src/app.rs`）が候補パスを
順に試し、最初に読めたシステムフォント（Windows: msgothic.ttc →
meiryo.ttc → meiryob.ttc → YuGothM.ttc → YuGothR.ttc → NotoSansJP-VF.ttf、
Linux: NotoSansCJK-Regular.ttc の各配置、macOS: ヒラギノ角ゴシック /
Hiragino Sans GB）を `system_jp` という名前で Proportional / Monospace
両ファミリの先頭に登録する（.ttc は ab_glyph が先頭フェイスを読む）。
フォントは同梱せず、読めたパスはログに残す。どれも無ければ標準フォントの
まま起動する。

## 起動の防御と診断（v0.2.1〜）

実機（Surface Laptop 5 / Iris Xe 内蔵 GPU のみ）で v0.2.0 が白画面で
落ちた件を受けたホットフィックス。シミュレーションの挙動は不変。

- **ファイルログ**: `src/log.rs`（std のみ、新規依存なし）。起動の各段階、
  列挙した全アダプタ（名前・device_type・backend=Dx12/Vulkan/Gl）、
  選んだアダプタ、デバイス作成（features/limits 要約）、サーフェス
  capabilities と選択形式、egui 初期化、GPU/CPU sim 生成、バックエンド
  決定、初回フレーム描画を `hybrid-sim-studio.log`（exe の隣、書けなければ
  temp）へ 1 行ずつ flush 付きで記録。panic フックが panic 内容と場所を、
  `device.on_uncaptured_error` が wgpu エラーを同じログへ追記する。
- **デバイス取得のリトライ**: 候補は HighPerformance の request_adapter
  結果 →（無ければ）ソフトウェア fallback → 列挙した全アダプタの順。
  `request_device` が失敗したらログに残して次の候補を試し、全滅時のみ終了。
  要求 limits は `Limits::downlevel_defaults().using_resolution(adapter.limits())`
  に下げた（従来は `Limits::default()`）。
- **サーフェス防御**: capabilities（formats / alpha_modes / present_modes の
  件数と中身）をログに残してから選択。formats が空なら明示メッセージで終了、
  alpha_modes が空なら Opaque で代替。
- **GPU sim の障害分離と遅延生成**: WaveSim / FluidSim は
  `Option` 化し、各生成を Validation エラースコープで囲む。失敗した sim は
  None になり、そのモジュールはフレーム単位で CPU ステップにフォールバック。
  初期バックエンドが CPU の場合は GPU sim を生成せず、GPU/Auto へ
  切り替えた時点で遅延生成する（グリッド再構築時も GPU バックエンド時のみ再生成）。
  エラー文字列は `gpu_error` としてパネルに赤字表示し、CPU モードの
  利用可能性を併記する。

## ロードマップ

- **v0.2 CPU フォールバック（実装済み）**: CPU ソルバー（Rayon）と
  Auto / GPU / CPU バックエンド切替、ソフトウェアアダプタでの起動継続。
- **粒子（次期）**: 流体の速度場で advect される粒子（数万〜数十万）を追加。
  GPU で粒子位置を更新し、流体表示に重ねる。粒子数と寿命を GUI で調整。
- **v0.3 音響の本格版**: 部屋（壁）・スピーカー・リスナーを GUI で配置し、
  Wave モジュールを音響伝播として使う。リスナー位置のプローブ履歴を
  CPU で FFT して周波数特性グラフを表示。残響時間の簡易推定も CPU 側。
- **プリセット保存/読込**: パラメータ一式を JSON で GUI から保存/読込
  （ファイルダイアログ使用、CLI なし）。
- **書き出し**: 表示テクスチャの PNG 保存、連番 PNG / 動画書き出し。
- その他候補: 反応拡散（Gray-Scott）モジュール追加（同じ格子基盤で可能）、
  圧力反復回数の GUI 調整、複数 GPU 対応、CPU/GPU 同時分割計算（真の同時ハイブリッド）。
