# landing_estimation

落下位置推定PC用の独立したPythonプロジェクト。ROS 2やFlorence-2のインストールは不要。
C1はJetsonの時刻付きMJPEG、C2はこのPCのUSBカメラを使う。
ロボットが校正時のhome姿勢で停止している間だけ使用する。移動補償や静止判定は未実装。

## カメラなしで確認

Python 3.10以上を推奨。デモとテストはNumPyとOpenCVだけで実行できる。

```bash
cd ~/landing_estimation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy opencv-python
python main.py --demo
python -m unittest -v
```

デモは高さ1.5 mから初速 (0.4, -0.2, 0) m/s で投げた物体を仮想カメラに投影し、
画像上の中心点から軌道を復元する。最終予測は約 (0.221, -0.111) m。
画像認識とネットワーク送信は行わない。

## 実機準備

1. 推論PCの仮想環境でGPU環境に合うPyTorchを準備し、`python -m pip install -r requirements.txt`。
   [Ultralytics YOLO-World](https://docs.ultralytics.com/models/yolo-world/) を利用する。
   初回は重みとテキストエンコーダー等の取得にネットワークが必要になる場合がある。
2. Jetsonで `cd ~/florence2_work && python3 jetson_c1_server.py --camera 4`。
   Florence-2と同じ配信を共有する。各JPEGのContent-Length、X-Frame-Id、X-Capture-Stamp-Nsが必須。
3. JetsonとPCのUnix時刻を同期する。時刻は両方ともカメラ読み取り完了時の近似値。
   露光時刻との差と通信遅延を測定する。時刻差20 ms以内のペアを使い、
   推論終了時に250 msより古い画像、10 msを超えて未来の画像は無効にする。
4. `cp config.example.json config.json`。例は仮想カメラ専用。
   c1_url、c2_device、検出対象の英語名target、confidence、weightsを設定する。
   両カメラを実際の解像度で校正し、下記パラメータを実測値に置換した後に calibrated を true にする。
5. 各PCの `~/.config/robot_network.json` に実際のIPv4アドレスを保存する。
   記入例は `{"jetson_ip":"192.0.2.10","florence_ip":"192.0.2.20"}`。
   c1_url がテンプレートのままならJetsonの /video を使う。明示したURLが優先される。
6. 校正した姿勢で静止している場合だけ config.json の stationary を true にする。
   自動で静止判定はしない。毎回の確認には false のまま `--stationary` を指定する。
   移動開始前に推定を止める。
7. `python main.py --no-post` で結果を確認後、`python main.py` で起動する。
   既定の設定ファイルはmain.pyと同じ場所のconfig.json。
   テンプレートの post_to_jetson=true ならJetsonの8100番 /landing に送信し、
   条件成立時に車体が動き得る。falseまたはキーなしなら標準出力のみ。
   `--config PATH` と `--post URL` で個別指定可能。デモは送信しない。

## 校正と推定

- home原点の右手系、Z上向き、単位m。X・Yの正方向はJetson側のhomeに合わせる。
  sizeは[幅,高さ]、Kは内部行列、DはOpenCVの[k1,k2,p1,p2,k3]。
  Rはhomeからカメラへの回転行列、center_mはhomeでのカメラ位置C。
  カメラ座標は R (X - C)。OpenCVの外部並進tからは C = -Rᵀt。
- contact_z_mは接地時の対象中心の高さ。床がZ=0ならボール半径を指定する。
  max_radius_mはhomeからの許容半径で、既定0.5 m。現在位置からの距離ではない。
- 各画像で検出が1件のときだけ、矩形中心を歪み補正して三角測量する。
  視差不足、再投影誤差4 px超、観測間隔150 ms超、位置の急変、欠測、複数候補で追跡を切る。
  単一対象を想定し、複数物体の識別や再同定は行わない。
- 直近400 ms内の5点以上、期間100 ms以上で水平等速・鉛直重力加速度9.80665 m/s²の軌道を
  最小二乗推定する。空気抵抗やバウンドは扱わない。最大残差4 cm超、予測時間2秒超、
  接地済みや範囲外は無効。しきい値は暫定で実測検証が必要。

## 返球条件と通信

homeの+Yを相手方向に合わせる。C2を含む2視点から三角測量したYと撮影時刻の差分で
vy_mpsを計算する。打ち出し中も両カメラの追跡を続ける。以下はconfig.jsonの暫定値。

- epsilon_mps=0.1。速度が +0.1 m/s 超で打ち出し、−0.1 m/s 未満で返球。
  境界を含む中間域では予測を保留し、返球区間を切る。
- direction_frames=3。負方向が連続3区間で返球と判定。最初の負方向変位の終点からだけ
  軌道を近似する。5点以上、100 ms以上必要。欠測・追跡切れで全履歴を破棄する。
- require_outbound=false なら返球から観測開始可能。trueでは同一追跡で連続した
  正方向の移動を先に確認する必要がある。
- home_boundary_y_m=0.0。予測着地点がこの値より小さいYのときだけ自陣とする。
  実際の境界、軸の向き、速度のノイズは実測し、Jetsonの同名設定も合わせる。

有効な返球だけを標準出力にJSONで表示する。未検出、打ち出し中、判定保留、
予測無効時には予測JSONもHTTP送信もない。送信有効時はJetsonの GET /ready で
待機状態と移動条件を確認してから POST /landing する。通信失敗時は送信を見送り、
過去の予測を再送しない。両プロジェクトを同時に更新すること。

- direction=inbound、vy_mps、inbound_frames（連続負方向区間数）、samples（近似点数）。
- source_idは起動、track_idは追跡、return_idは連続した返球区間、prediction_idは観測ごと。
- valid=true、frame_id=home、unit=m、x_mとy_mは絶対位置。
  observation_stamp_nsは両撮影時刻の中間、landing_stamp_nsは着地時刻。
  c1_stamp_ns、c2_stamp_nsと合わせUnix時刻のナノ秒。max_error_mは近似の最大残差。

既定のJetsonでは準備時間だけで1秒必要。短い飛行では予測が表示されても送信しない。
実機キャリブレーション、同時配信の負荷、移動時間の評価が必要。

## 校正済みC2を別のLinux PCで使う

同じ実機のLifeCam HD-5000を使う。config.jsonはGit管理外なので、移行時は必ず一緒にコピーする。
c2.model が指定されると c2_device より優先してLinuxのsysfsから映像デバイスを選ぶ。
同型機が複数あると識別できないため、校正した個体だけを接続する。
起動・再接続時に自動フォーカスを切り、c2.focus（校正値9）を設定して読み戻す。
使用中は約1秒ごとに確認し、ずれがあれば再接続する。設定はOS全体で常駐しない。

単体確認にはNumPyとOpenCVを使用する。YOLO、Jetson、外部校正は不要。

```bash
cd ~/landing_estimation
python cameras.py
```

autofocus off, focus=9 と C2 OK (640, 480) を確認する。
移行用ZIPには仮想環境、モデル、各PCのネットワーク設定は含めない。
本番時は外部校正が必要。別個体には同じ内部校正値を流用しない。
