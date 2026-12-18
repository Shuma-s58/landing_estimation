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

## Jetsonへの暫定JSON契約

1観測ごとにJSONを1行出力し、送信指定時のみ同じ内容をHTTP POSTする。
再送はせず、送信タイムアウト設定は0.1秒。送信遅延は処理周期に影響する。

- valid=true なら x_m、y_m はhome絶対座標。frame_id は home、unit は m。
  observation_stamp_ns は両観測の中間時刻、landing_stamp_ns は予測接地時刻。
  c1_stamp_ns、c2_stamp_ns と合わせUnix時刻のナノ秒。
- source_idは起動ごと、track_idは追跡ごと、prediction_idは観測ペアごとに発行する。
  samplesは観測数、max_error_mは軌道の最大残差であり着地点誤差の保証ではない。
- valid=false は reason を参照。ペア取得不能時は source_id、reported_stamp_ns、
  reason=no_pair のみをvalidに添える。通信途絶時も以前の予測は使わない。

このプログラムは移動指令を発行しない。Jetsonブリッジで送信元、座標系、鮮度、
残り時間、可動範囲、ミッション状態を再検証し、連続予測から目標を確定する必要がある。
ブリッジ、実機キャリブレーション、同時配信の負荷・精度評価は別作業。
