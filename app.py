import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

from data import load_data, split
from models import make_scratch, make_sklearn

# ── Sahifa sozlamalari ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Yurak Kasalligi Bashorati",
    page_icon="❤️",
    layout="wide"
)

# ── Stil ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;600&display=swap');
    html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
    .metric-card {
        background: #f8f9fb;
        border-left: 4px solid #e74c3c;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    .metric-card h4 { margin: 0 0 4px 0; font-size: 13px; color: #666; }
    .metric-card p  { margin: 0; font-size: 22px; font-weight: 600; color: #1a1a2e; }
    .section-title {
        font-size: 18px; font-weight: 600;
        border-bottom: 2px solid #e74c3c;
        padding-bottom: 6px; margin: 24px 0 14px 0;
        color: #1a1a2e;
    }
    .result-box-pos {
        background: #fdecea; border: 1px solid #e74c3c;
        border-radius: 10px; padding: 16px; text-align: center;
    }
    .result-box-neg {
        background: #eafaf1; border: 1px solid #27ae60;
        border-radius: 10px; padding: 16px; text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ── Modellarni o'qitish (bir marta, natija keshda saqlanadi) ─────────────────
@st.cache_resource(show_spinner="Modellar o'qitilmoqda...")
def load_models():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split(X, y)
    X_train, X_test = X_train.to_numpy(), X_test.to_numpy()

    scratch_model, sklearn_model = make_scratch(), make_sklearn()
    scratch_model.fit(X_train, y_train)
    sklearn_model.fit(X_train, y_train)
    return scratch_model, sklearn_model, list(X.columns), X_train[:20], X_test, y_test

scratch_model, sklearn_model, feature_names, background_data, X_test, y_test = load_models()

# ── Baholash funksiyasi ──────────────────────────────────────────────────────
def evaluate_model(model, X, y, label):
    preds = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "Model"    : label,
        "Accuracy" : accuracy_score(y, preds),
        "Precision": precision_score(y, preds, zero_division=0),
        "Recall"   : recall_score(y, preds, zero_division=0),
        "F1"       : f1_score(y, preds, zero_division=0),
        "ROC-AUC"  : roc_auc_score(y, proba),
        "preds"    : preds,
        "proba"    : proba,
    }

# ── Navigatsiya ─────────────────────────────────────────────────────────────
st.sidebar.title("❤️ Yurak Kasalligi")
page = st.sidebar.radio(
    "Sahifalar",
    ["🔍 Bashorat", "📊 Model Taqqoslash", "🌲 Daraxt Ko'rinishi"]
)
st.sidebar.markdown("---")
st.sidebar.caption("Scratch RF vs Sklearn RF")

# ════════════════════════════════════════════════════════════════════════════
# 1) BASHORAT SAHIFASI
# ════════════════════════════════════════════════════════════════════════════
if page == "🔍 Bashorat":
    st.title("❤️ Yurak Kasalligi Bashorati")
    st.caption("Qo'lda yozilgan Random Forest modeli asosida bashorat. Shifokor maslahatini almashtirmaydi.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-title">Shaxsiy ma\'lumotlar</div>', unsafe_allow_html=True)
        age  = st.number_input("Yosh", 1, 120, 50)
        sex  = st.selectbox("Jinsi", ["Ayol", "Erkak"])
        chol = st.number_input("Xolesterin (mg/dl)", 50, 700, 200)
        trestbps = st.number_input("Qon bosimi (mm Hg)", 50, 250, 120)
        fbs  = st.selectbox("Qonda shakar > 120 mg/dl?", ["Yo'q", "Ha"])
        thalach = st.number_input("Maks. yurak urish tezligi", 50, 250, 150)

    with col2:
        st.markdown('<div class="section-title">Tibbiy ko\'rsatkichlar</div>', unsafe_allow_html=True)
        cp = st.selectbox("Ko'krak og'rig'i turi",
            ["oddiy angina", "noodatiy angina", "angina emas", "alomat yo'q"])
        restecg = st.selectbox("EKG natijasi",
            ["normal", "anomaliya bor", "gipertrofiya"])
        exang   = st.selectbox("Jismoniy mashqda og'riq?", ["Yo'q", "Ha"])
        oldpeak = st.number_input("Oldpeak (ST pasayish)", 0.0, 10.0, 1.0, 0.1)
        slope   = st.number_input("ST segment nishabi", 0, 2, 1)
        ca      = st.number_input("Asosiy tomirlar soni", 0, 4, 0)
        thal    = st.selectbox("Thal turi", ["normal", "doimiy nuqson", "qaytar nuqson"])

    # Mappinglar
    user_data = {
        "age": age,
        "sex": {"Ayol": 0, "Erkak": 1}[sex],
        "cp":  {"oddiy angina": 0, "noodatiy angina": 1, "angina emas": 2, "alomat yo'q": 3}[cp],
        "trestbps": trestbps, "chol": chol,
        "fbs": {"Yo'q": 0, "Ha": 1}[fbs],
        "restecg": {"normal": 0, "anomaliya bor": 1, "gipertrofiya": 2}[restecg],
        "thalach": thalach,
        "exang": {"Yo'q": 0, "Ha": 1}[exang],
        "oldpeak": oldpeak, "slope": slope, "ca": ca,
        "thal": {"normal": 0, "doimiy nuqson": 1, "qaytar nuqson": 2}[thal],
    }

    if st.button("🔍 Bashorat qilish", width="stretch"):
        input_df = pd.DataFrame([user_data])
        for col in feature_names:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[feature_names]
        X_input  = input_df.values.astype(float)

        pred  = scratch_model.predict(X_input)[0]
        proba = scratch_model.predict_proba(X_input)[0]

        st.markdown("---")
        r1, r2 = st.columns(2)

        with r1:
            if pred == 1:
                st.markdown(f"""
                <div class="result-box-pos">
                    <h2>⚠️ Xavf BOR</h2>
                    <p style="font-size:28px; font-weight:700; color:#e74c3c">{proba[1]*100:.1f}%</p>
                    <p style="color:#666">kasallik ehtimoli</p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-box-neg">
                    <h2>✅ Xavf YO'Q</h2>
                    <p style="font-size:28px; font-weight:700; color:#27ae60">{proba[0]*100:.1f}%</p>
                    <p style="color:#666">sog'lom ehtimoli</p>
                </div>""", unsafe_allow_html=True)

        with r2:
            fig, ax = plt.subplots(figsize=(4, 3))
            colors = ["#27ae60", "#e74c3c"]
            bars = ax.barh(["Sog'lom", "Kasallik"], [proba[0], proba[1]], color=colors, height=0.5)
            ax.set_xlim(0, 1)
            ax.set_xlabel("Ehtimollik")
            for bar, val in zip(bars, [proba[0], proba[1]]):
                ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                        f"{val*100:.1f}%", va='center', fontsize=10)
            ax.spines[['top','right']].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig, clear_figure=True)

        # SHAP
        st.markdown('<div class="section-title">SHAP Tahlil</div>', unsafe_allow_html=True)

        def model_predict(X):
            return scratch_model.predict_proba(np.array(X, dtype=float))[:, 1]

        explainer   = shap.Explainer(model_predict, background_data, feature_names=feature_names)
        shap_values = explainer(X_input)

        fig2 = plt.figure(figsize=(10, 5))
        shap.plots.waterfall(shap_values[0], show=False)
        st.pyplot(fig2, clear_figure=True)

        # SHAP jadval
        shap_df = pd.DataFrame({
            "Feature": feature_names,
            "SHAP qiymati": shap_values.values[0],
            "Ta'sir": ["Xavfni oshirdi ↑" if v > 0 else ("Xavfni kamaytirdi ↓" if v < 0 else "Neytral")
                       for v in shap_values.values[0]]
        }).sort_values("SHAP qiymati", key=abs, ascending=False)

        st.dataframe(shap_df.style.format({"SHAP qiymati": "{:.4f}"}), width="stretch")

        with st.expander("📋 Kiritilgan ma'lumotlar"):
            st.dataframe(input_df, width="stretch")


# ════════════════════════════════════════════════════════════════════════════
# 2) MODEL TAQQOSLASH SAHIFASI
# ════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Taqqoslash":
    st.title("📊 Scratch RF vs Sklearn RF — To'liq Taqqoslash")

    scratch_res = evaluate_model(scratch_model, X_test, y_test, "Scratch RF")
    sklearn_res = evaluate_model(sklearn_model, X_test, y_test, "Sklearn RF")

    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

    # ── Metrikalar kartochkalari ─────────────────────────────────────────────
    st.markdown('<div class="section-title">Asosiy Metrikalar</div>', unsafe_allow_html=True)

    header_cols = st.columns([2, 1, 1])
    header_cols[1].markdown("**🔵 Scratch RF**")
    header_cols[2].markdown("**🟢 Sklearn RF**")

    for m in metrics:
        cols = st.columns([2, 1, 1])
        s_val = scratch_res[m]
        k_val = sklearn_res[m]
        cols[0].markdown(f"**{m}**")
        cols[1].metric("Scratch RF", f"{s_val:.4f}", delta=None, label_visibility="collapsed")
        cols[2].metric("Sklearn RF", f"{k_val:.4f}", delta=f"{k_val - s_val:+.4f}", label_visibility="collapsed")

    # ── Bar chart taqqoslash ─────────────────────────────────────────────────
    st.markdown('<div class="section-title">Metrikalar Diagrammasi</div>', unsafe_allow_html=True)

    x = np.arange(len(metrics))
    width = 0.35
    s_vals = [scratch_res[m] for m in metrics]
    k_vals = [sklearn_res[m] for m in metrics]

    fig, ax = plt.subplots(figsize=(10, 4))
    b1 = ax.bar(x - width/2, s_vals, width, label="Scratch RF",  color="#3498db", alpha=0.85)
    b2 = ax.bar(x + width/2, k_vals, width, label="Sklearn RF",  color="#2ecc71", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Qiymat")
    ax.legend()
    ax.spines[['top','right']].set_visible(False)
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.2f}", ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)

    # ── Confusion Matrix ─────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Confusion Matrix</div>', unsafe_allow_html=True)

    cm_col1, cm_col2 = st.columns(2)

    for res, col, title, color in [
        (scratch_res, cm_col1, "Scratch RF", "Blues"),
        (sklearn_res, cm_col2, "Sklearn RF", "Greens"),
    ]:
        cm = confusion_matrix(y_test, res["preds"])
        fig, ax = plt.subplots(figsize=(4, 3.5))
        im = ax.imshow(cm, interpolation='nearest', cmap=color)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel("Bashorat"); ax.set_ylabel("Haqiqat")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Sog'lom", "Kasallik"])
        ax.set_yticklabels(["Sog'lom", "Kasallik"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                        fontsize=16, fontweight='bold',
                        color='white' if cm[i, j] > cm.max()/2 else 'black')
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        col.pyplot(fig, clear_figure=True)

    # ── ROC Curve ────────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">ROC Curve</div>', unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    for res, color, label in [
        (scratch_res, "#3498db", f"Scratch RF (AUC={scratch_res['ROC-AUC']:.3f})"),
        (sklearn_res, "#2ecc71", f"Sklearn RF (AUC={sklearn_res['ROC-AUC']:.3f})"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, res["proba"])
        ax.plot(fpr, tpr, color=color, lw=2.5, label=label)

    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label="Tasodifiy model")
    ax.fill_between([0,1],[0,1], alpha=0.05, color='gray')
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve Taqqoslash", fontsize=14)
    ax.legend(fontsize=11)
    ax.spines[['top','right']].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)

    # ── Feature Importance ───────────────────────────────────────────────────
    st.markdown('<div class="section-title">Feature Importance (Sklearn RF)</div>', unsafe_allow_html=True)

    importances = sklearn_model.feature_importances_
    fi_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors_fi = ["#e74c3c" if v == fi_df["Importance"].max() else "#3498db"
                 for v in fi_df["Importance"]]
    ax.barh(fi_df["Feature"], fi_df["Importance"], color=colors_fi, alpha=0.85)
    ax.set_xlabel("Muhimlik darajasi")
    ax.set_title("Feature Importance", fontsize=13)
    ax.spines[['top','right']].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)

    # ── Prediction farqlari ──────────────────────────────────────────────────
    st.markdown('<div class="section-title">Prediction Taqqoslash</div>', unsafe_allow_html=True)

    same = int(np.sum(scratch_res["preds"] == sklearn_res["preds"]))
    diff = int(np.sum(scratch_res["preds"] != sklearn_res["preds"]))
    total = len(y_test)

    c1, c2, c3 = st.columns(3)
    c1.metric("Jami test namunalari", total)
    c2.metric("✅ Bir xil bashoratlar", same, f"{same/total*100:.1f}%")
    c3.metric("⚠️ Farqli bashoratlar", diff, f"-{diff/total*100:.1f}%")

    # Detallar
    compare_df = pd.DataFrame({
        "Haqiqat":    y_test,
        "Scratch RF": scratch_res["preds"],
        "Sklearn RF": sklearn_res["preds"],
        "Scratch prob": scratch_res["proba"].round(3),
        "Sklearn prob": sklearn_res["proba"].round(3),
        "Farq":       (scratch_res["preds"] != sklearn_res["preds"]).astype(int),
    })
    compare_df.index.name = "№"

    show_diff = st.checkbox("Faqat farqli natijalarni ko'rsatish")
    if show_diff:
        st.dataframe(compare_df[compare_df["Farq"] == 1], width="stretch")
    else:
        st.dataframe(compare_df, width="stretch")


# ════════════════════════════════════════════════════════════════════════════
# 3) DARAXT KO'RINISHI
# ════════════════════════════════════════════════════════════════════════════
elif page == "🌲 Daraxt Ko'rinishi":
    st.title("🌲 Random Forest — Daraxt Vizualizatsiyasi")
    st.caption("Scratch modelidagi daraxtlardan birini ko'rish")

    tree_idx = st.slider("Daraxt raqami", 0, len(scratch_model.trees) - 1, 0)
    max_depth_show = st.slider("Ko'rsatiladigan chuqurlik", 1, 5, 3)

    tree = scratch_model.trees[tree_idx]

    BOX_DECISION = dict(boxstyle="round,pad=0.3", fc="#d6eaf8", ec="#2980b9", lw=1.5)
    BOX_LEAF_0   = dict(boxstyle="round,pad=0.3", fc="#d5f5e3", ec="#27ae60", lw=1.5)
    BOX_LEAF_1   = dict(boxstyle="round,pad=0.3", fc="#fadbd8", ec="#e74c3c", lw=1.5)

    def draw_tree(ax, node, x, y, dx, dy, cur_depth=0):
        if node is None or cur_depth >= max_depth_show:
            if cur_depth >= max_depth_show and node and not node.is_leaf_node():
                ax.text(x, y, "...", ha="center", va="center", fontsize=9,
                        bbox=dict(boxstyle="round", fc="#eee", ec="gray"))
            return

        if node.is_leaf_node():
            lbl = f"Sog'lom\n(0)" if node.value == 0 else f"Kasallik\n(1)"
            box = BOX_LEAF_0 if node.value == 0 else BOX_LEAF_1
            ax.text(x, y, lbl, ha="center", va="center", fontsize=8, bbox=box)
            return

        fn = feature_names[node.feature] if node.feature < len(feature_names) else f"f{node.feature}"
        lbl = f"{fn}\n≤ {node.threshold:.2f}"
        ax.text(x, y, lbl, ha="center", va="center", fontsize=8, bbox=BOX_DECISION)

        child_y = y - dy
        if node.left:
            lx = x - dx
            ax.annotate("", xy=(lx, child_y + 0.04), xytext=(x, y - 0.04),
                        arrowprops=dict(arrowstyle="->", color="#555", lw=1.2))
            ax.text((x+lx)/2 - 0.005, (y+child_y)/2, "Ha", fontsize=8, color="#27ae60")
            draw_tree(ax, node.left,  lx, child_y, dx/1.9, dy, cur_depth+1)

        if node.right:
            rx = x + dx
            ax.annotate("", xy=(rx, child_y + 0.04), xytext=(x, y - 0.04),
                        arrowprops=dict(arrowstyle="->", color="#555", lw=1.2))
            ax.text((x+rx)/2 + 0.005, (y+child_y)/2, "Yo'q", fontsize=8, color="#e74c3c")
            draw_tree(ax, node.right, rx, child_y, dx/1.9, dy, cur_depth+1)

    fig, ax = plt.subplots(figsize=(18, 10))
    ax.set_title(f"{tree_idx+1}-daraxt (chuqurlik ≤ {max_depth_show})",
                 fontsize=14, fontweight='bold')
    draw_tree(ax, tree.root, x=0.5, y=0.92, dx=0.22, dy=0.18)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)

    # Qo'llanma
    with st.expander("🎨 Ranglar haqida"):
        st.markdown("""
        - 🔵 **Ko'k quti** — qaror tugunlari (feature bo'yicha bo'linadi)
        - 🟢 **Yashil barg** — Sog'lom natija (0)
        - 🔴 **Qizil barg** — Kasallik natijasi (1)
        - `...` — shu joyda yana tugunlar bor, lekin chuqurlik chegaralangan
        """)
