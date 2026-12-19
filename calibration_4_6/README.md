# C1・C2の内部校正（640×480）

1. checkerboard_9x6_25mm.pdf をA4横、100%で印刷する。盤面の幅250 mm、高さ175 mmを測り、反りのない板に貼る。周囲の白い余白を残す。
2. カメラを使用する他のアプリを終了。下記を1台ずつ実行する。

```bash
cd ~/landing_estimation/calibration_4_6
~/yolo_venv/bin/python calibrate.py 4
~/yolo_venv/bin/python calibrate.py 6
```

3. C2のみ、実使用距離でピントを合わせ、小文字の L キーで固定する。固定設定は終了時に戻さない。再接続後は保存した focus 値を再設定する。オートフォーカスを再開する場合は `v4l2-ctl -d /dev/video6 --set-ctrl focus_automatic_continuous=1` を使用する。この場合は校正時の条件が変わる。
4. 盤面全体を映し、Board: True で静止させてスペースキー。中央・四隅・上下左右、近距離・遠距離、縦横それぞれ20〜40度傾けた姿勢を含め、20〜30枚撮る。カウントが増えない場合は位置や角度を変える。Uで直前の1枚を削除する。
5. 20枚以上でFを押す。失敗時は端末のメッセージを確認する。Qで保存せず中止する。成功時は同じフォルダの c1_intrinsics_*.json / c2_intrinsics_*.json に結果と交点を保存する。画像は保存しない。
6. 本番位置に固定後、home基準で既知の点を使って外部校正を行う。内部校正だけでは config.json の calibrated は true にしない。
