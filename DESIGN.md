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
- グリッド: 128 / 256 / 512 / 1024（デフォルト 256、1024 は GPU 推奨）、モジュール共通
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
5. 圧力 Jacobi 反復（20 / 40 / 80 回、GUI 選択。偶数回なので結果は常に pressure[0] に戻る）
6. 勾配差し引き（非圧縮化）
7. 渦度増強（v0.3、任意）: curl 計算 → confinement force を速度へ加算
8. 煙バッファ → 表示テクスチャ

既知の簡略化: 粘性は速度散逸で代用。

サブステップ（Wave / Fluid 共通、v0.3）: 1 フレームに 1 / 2 / 4 ステップ進める
（Fluid の 2 回目以降は splat なし）。品質プリセット Standard / High / Ultra は
グリッド・Jacobi 回数・サブステップ・渦度 ON/OFF の一括設定で、個別変更は常に可能。

渦度増強の定式化（GPU `fluid_curl.wgsl` + `fluid_vorticity.wgsl`、CPU も同一）:
- curl: ω = ∂v/∂x − ∂u/∂y（中心差分）
- N = ∇|ω| / |∇|ω||（分母は 1e-5 で下限クランプ）
- force = strength × (N × ω) × dt、ただし ω をベクトル (0, 0, ω) として
  N × ω = (N.y·ω, −N.x·ω)。これを速度に加算する（Fedkiw et al. の標準形）

### Acoustic（v0.3）— 物理ベース FDTD 音響

波動方程式の格子コアを物理パラメータで駆動するモジュール。GPU は専用
シェーダ `acoustic.wgsl`（Wave とは別 pipeline）、CPU は `CpuAcousticSim`
が同じ式を解く。どちらもリスナー圧力を毎ステップ記録する（GPU は
デバイス上のリングバッファへシェーダが書き込み、解析時に一括読み戻し。
毎ステップ読み戻しはしない）。

物理:
- 正方形の部屋、一辺 L [m]。格子 N → dx = L / N [m]
- 音速 c = 343 m/s
- 時間刻みは 2D CFL 条件に安全率 0.9: dt = 0.9 · dx / (c·√2)。
  このとき Courant 数 C = c·dt/dx = 0.9/√2 ≈ 0.636 < 1/√2 で安定
- 精度限界は 10 点/波長ルール: f_max = c / (10·dx)。UI に常時表示する。
  実測値（コードの計算）: L=5 m, N=512 → dx = 9.766 mm, dt = 18.12 µs,
  f_max = 3512 Hz, サンプルレート ≈ 55.2 kHz。N=1024 → dx = 4.883 mm,
  dt = 9.06 µs, f_max = 7025 Hz
- dt が小さいためリアルタイムではなく「ステップ予算（10/50/200/1000
  steps/frame）だけ進めてから解析する」方式。シミュレーション時間と
  実行速度比（sim 秒/実秒）を UI 表示する

吸音モデル（正直な近似）: 壁（障害物セル）または外周に隣接するセルに、
毎ステップ振幅係数 (1 − 0.5·α)（α = 吸音率 0〜0.9）を掛ける単純な
エネルギー損失型境界。周波数・入射角に依存するインピーダンスモデル
ではない。反射イベント単位ではなく境界層を連続的に減衰させるため、
α と実測吸音率の直接対応は主張しない（相対比較と RT60 の桁感覚用）。

解析（CPU、`src/acoustic.rs`、rustfft 使用）:
- 周波数応答: リスナー記録に Hann 窓 → FFT → 対数周波数軸
  （20 Hz〜f_max）でバンド内ピーク保持、ピークを 0 dB とする相対 dB 表示
- RT60: Schroeder 積分（後方積分したエネルギー減衰曲線）で −5 dB と
  −35 dB の通過時刻を線形補間で求め、傾きを −60 dB へ外挿
  （T60 = (t₋₃₅ − t₋₅) × 2）。−35 dB まで減衰しない場合は推定せず
  「測定不可（減衰不足）」とする
- 記録はリングバッファ 200,000 サンプル（5 m・512 で約 3.6 秒、
  1024 で約 1.8 秒）

検証（単体テスト）: CFL/dt/f_max の既知値照合、既知 T60 = 0.5 s の
合成指数減衰ノイズ IR での RT60 推定（±25% 以内）、440 Hz 正弦波の
FFT ピーク（±1 bin）、吸音 0.8 のエネルギーが吸音 0.0 より小さいこと。

### Acoustic 実務拡張（v0.4）

矩形の部屋:
- 幅 W・高さ H [m] を独立に設定（各 2〜30 m）。格子は N×N のまま
  dx = W/N、dy = H/N とし、FDTD 更新は軸別係数に一般化する:
  `next = 2c − prev + coef_x·(左+右−2c) + coef_y·(下+上−2c)`、
  coef_x = (c·dt/dx)²、coef_y = (c·dt/dy)²
- dt は異方性格子の CFL 条件 dt = 0.9 / (c·√(1/dx² + 1/dy²))。
  このとき coef_x + coef_y = 0.9² = 0.81 ≤ 1 で安定。正方形では
  従来式 dt = 0.9·dx/(c·√2) に一致する
- f_max = c / (10·min(dx, dy))。実測値（コードの計算）: 6 m × 4 m、
  N=512 → dx = 11.719 mm、dy = 7.813 mm、dt = 17.06 µs、
  f_max = 4390.4 Hz、サンプルレート ≈ 58.6 kHz
- 係数は `AcousticParams.coef_x / coef_y` として WGSL / CPU で共有する

オクターブ帯域 RT60:
- 帯域は 125 / 250 / 500 / 1k / 2k / 4k Hz（中心周波数）。中心が
  f_max 以上の帯域は解析対象外として UI に明示する
- 帯域抽出は FFT 領域のゼロ位相バンドパス: IR を 2 の累乗に
  ゼロパディングして FFT し、帯域外 bin（帯域端は fc/√2 と fc·√2）を
  0 にして逆 FFT する。マスクが実数・対称なので位相歪みはゼロで、
  Schroeder 積分の前提（エネルギー減衰だけを見る）と相性が良い
- 帯域ごとに広帯域と同じ Schroeder −5/−35 dB 外挿で RT60 を推定し、
  −35 dB に届かない帯域は「測定不可」とする。検証: 広帯域 T60 = 0.5 s
  の減衰ノイズ IR で 500 Hz / 1 kHz 帯域が ±30% 以内

1/3 オクターブ平滑化: 応答グラフの各点について ±1/6 オクターブ内の
点の dB 平均を取る（`smooth_third_octave`）。グラフ表示と応答 CSV は
同じ平滑化済みカーブを使う。A/B 基準カーブも同じ処理で重ねる。

書き出し（`src/export.rs`）:
- 応答 CSV: ヘッダコメントに部屋寸法・グリッド・dx・dy・dt・
  サンプルレート・f_max・吸音率・音源/リスナー座標と広帯域 RT60、
  帯域別 RT60 表を含み、本体は freq_hz,db[,reference_db]
- 波形 WAV: リスナー記録を 16 bit モノラル、サンプルレート = 1/dt
  の四捨五入で hound により書き出す
- 波形 CSV: time_s,pressure
- PNG: 表示テクスチャ（シェーダ/CPU アップロードが作った画面その
  もの）を staging バッファへ読み戻してエンコードする。行ピッチは
  wgpu の 256 バイト整列に合わせて詰め直す

### プロジェクトファイル形式（v0.4、`src/project.rs`）

- JSON（serde_json）。先頭に `version`（現在 1）。未知の版は
  エラーとしてステータス行に表示し、panic しない
- 内容: モジュール、グリッド、バックエンドモード、品質設定
  （Jacobi 回数・サブステップ・渦度）、Wave/Fluid のパラメータ、
  Acoustic の部屋幅・高さ・吸音率・音源モード/周波数・音源位置・
  リスナー位置・ステップ予算
- 障害物ビットマップはアプリ内で全モジュール共有の 1 枚なので
  1 回だけ保存する: grid×grid バイト（0/1）を base64（標準
  アルファベット、パディング付き）化した文字列。読込時に長さが
  グリッドと一致しない場合はエラーにする
- 読込時はグリッドが変われば先に再構築し、その後に障害物と
  パラメータ・位置を適用する（再構築が位置と障害物をリセットする
  ため順序が重要）

### 壁ツール（v0.4）

壁/壁消去ブラシに形状を追加: 点（従来の円スタンプ連打）、直線
（ドラッグ区間に沿って円スタンプを補間）、矩形（ドラッグ開始点と
離した点の間の枠だけを、離した瞬間に確定）。障害物は全モジュール
共有なので、3 モジュールすべてに同じ描画が効く。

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
- **v0.3 音響の本格版（実装済み）**: 部屋（壁）・スピーカー・リスナーを
  GUI で配置する FDTD 音響モジュール（上記「Acoustic」節）。リスナー
  記録の FFT 周波数応答と Schroeder RT60 推定を CPU で行う。
  残課題: 3D 化、矩形（非正方形）部屋、周波数依存の吸音モデル、
  インピーダンス境界。
- **プリセット保存/読込**: パラメータ一式を JSON で GUI から保存/読込
  （ファイルダイアログ使用、CLI なし）。
- **書き出し**: 表示テクスチャの PNG 保存、連番 PNG / 動画書き出し。
- その他候補: 反応拡散（Gray-Scott）モジュール追加（同じ格子基盤で可能）、
  圧力反復回数の GUI 調整、複数 GPU 対応、CPU/GPU 同時分割計算（真の同時ハイブリッド）。
