import streamlit as st
import pandas as pd
import joblib

# ページ基本設定
st.set_page_config(page_title="保護猫の里親マッチング予測アプリ", page_icon="🐾")

st.title("🐾 保護猫の里親マッチング予測アプリ")
st.write("猫の特徴を入力すると、シェルターからの譲渡（里親決定）の可能性を予測します。")

# 1. 学習済みモデルとカラム構成の読み込み
@st.cache_resource
def load_model():
    data = joblib.load("cat_adoption_model.pkl")
    return data["model"], data["columns"]

try:
    model, model_columns = load_model()
except Exception as e:
    st.error(f"モデルの読み込みに失敗しました: {e}")
    st.stop()

# 2. 入力フォーム
st.subheader("保護猫の情報を入力してください")

col1, col2 = st.columns(2)

with col1:
    age_months = st.slider(
        "年齢（月齢）", min_value=1, max_value=240, value=12, step=1,
        help="1歳 = 12ヶ月、2歳 = 24ヶ月、10歳 = 120ヶ月"
    )
    gender = st.selectbox(
        "性別", options=["Male", "Female"],
        format_func=lambda x: "オス" if x == "Male" else "メス"
    )

with col2:
    is_sterilized = st.selectbox(
        "去勢・避妊手術", options=["Yes", "No"],
        format_func=lambda x: "手術済み" if x == "Yes" else "未手術"
    )
    hair_type = st.selectbox(
        "毛の長さ", options=["Shorthair", "Medium Hair", "Longhair"],
        format_func=lambda x: {
            "Shorthair": "短毛（ショートヘア）",
            "Medium Hair": "中毛（ミディアム）",
            "Longhair": "長毛（ロングヘア）"
        }[x]
    )

# 3. 予測実行
if st.button("里親マッチング予測を実行する", type="primary"):
    input_data = {
        "age_months": [age_months],
        "is_sterilized": [is_sterilized],
        "gender": [gender],
        "hair_type": [hair_type]
    }
    input_df = pd.DataFrame(input_data)
    
    # 学習時と同じ形式にワンホットエンコーディング
    input_encoded = pd.get_dummies(input_df)
    
    # カラム構成を学習時の並びに整合（不足分は0補完）
    input_aligned = input_encoded.reindex(columns=model_columns, fill_value=0)
    
    # 確率の算出
    proba = model.predict_proba(input_aligned)[0][1]
    proba_percent = proba * 100
    
    # 全体平均（35.7%）との差分
    BASE_RATE = 35.7
    diff_rate = proba_percent - BASE_RATE
    
    st.markdown("---")
    st.subheader("📊 予測結果")
    
    # 施設平均比を緑/赤のバッジで表示
    st.metric(
        label="里親決定（譲渡成約）の予測確率",
        value=f"{proba_percent:.1f} %",
        delta=f"{diff_rate:+.1f} %（施設平均比）"
    )
    
    # 実態データに即した3段階評価
    if proba_percent >= 50:
        st.success("🟢 **早期の里親決定が非常に期待されます**\n\nシェルター平均（35.7%）を大きく上回る好条件です。通常の募集ルートでスムーズなマッチングが見込めます。")
    elif proba_percent >= 30:
        st.info("🟡 **標準的な推移が見込まれます**\n\nシェルターの標準的なレンジです。写真の工夫や譲渡会でのアピールにより、早期決定の確率をさらに高めることができます。")
    else:
        st.warning("🟠 **重点的な支援・アピールが推奨されます**\n\n長期滞在のリスクがあるため、SNSでの密着発信、預かりボランティアとの連携、譲渡前のアピール強化などが効果的です。")

# 4. 公式オープンデータのクレジット表示
st.markdown("---")
st.caption("Data source: City of Austin, Texas - Austin Animal Center Outcomes (Public Domain Open Data)")