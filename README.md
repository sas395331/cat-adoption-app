# 保護猫の里親マッチング予測

保護猫の年齢・性別・去勢／避妊の有無・毛の長さから、譲渡（Adoption）される確率を予測するStreamlitアプリです（個人学習用）。

## 構成
- `cat_model_training.ipynb`：データ取得、前処理、学習、評価
- `cat_adoption_model.pkl`：学習済みモデル（RandomForest）
- `app.py`：予測画面

## データと評価
- データ：City of Austin「Austin Animal Center Outcomes」の猫 10,000件
- 学習 8,000件／テスト 2,000件
- 正解率 83.35%（里親決定クラス：適合率 0.79、再現率 0.72）

## 実行方法
```
pip install -r requirements.txt
streamlit run app.py
```

## 既知の制約と今後の改善
- 去勢・避妊の有無は、退所時点の情報（`sex_upon_outcome`）から作成しています。譲渡前に手術が行われる場合、結果の情報が特徴量に混ざる（データリーク）ため、精度は実際より高く出ている可能性があります。
- 改善案：入所時点のデータに置き換えて再学習し、精度を比較する。
