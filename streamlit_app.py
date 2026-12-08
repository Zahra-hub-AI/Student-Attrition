"""
Student Dropout Prediction - Local Inference App
================================================
Loads the .pkl model files produced by colab_training.ipynb (or
train_and_save_models.py), then gives you a UI to test any new input.

Workflow
--------
1. Run colab_training.ipynb on Colab -> download student_dropout_models.zip
2. Unzip it so that the .pkl files sit in a `models/` folder next to this file
   (the zip is built so unzipping next to this file creates ./models/*.pkl)
3. pip install -r requirements.txt
4. streamlit run streamlit_app.py

You can optionally pick a different folder with:
   streamlit run streamlit_app.py -- --model-dir /path/to/models
"""

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ============== CONFIG ==============
APP_DIR = Path(__file__).parent
LOCAL_MODEL_DIR = APP_DIR / "models"                       # unzip the zip here
COLAB_MODEL_DIR = Path("/content/drive/MyDrive/Models/student_dropout")

MODEL_DIR = None
if LOCAL_MODEL_DIR.exists() and any(LOCAL_MODEL_DIR.glob("*.pkl")):
    MODEL_DIR = LOCAL_MODEL_DIR          # local: ./models
elif COLAB_MODEL_DIR.exists() and any(COLAB_MODEL_DIR.glob("*.pkl")):
    MODEL_DIR = COLAB_MODEL_DIR         # running inside Colab with Drive mounted

# Optional CLI override:  streamlit run streamlit_app.py -- --model-dir /somewhere
try:
    import sys
    _argv = sys.argv
    if "--model-dir" in _argv:
        MODEL_DIR = Path(_argv[_argv.index("--model-dir") + 1])
except Exception:
    pass

REQUIRED_FILES = [
    "feature_names.pkl", "label_mapping.pkl", "feature_meta.pkl",
    "scaler.pkl", "nystroem.pkl",
    "decision_tree.pkl", "linear_svm.pkl", "rbf_svm.pkl",
    "tree_metrics.pkl", "linear_svm_metrics.pkl", "rbf_svm_metrics.pkl",
    "feature_importances.pkl", "training_summary.pkl",
]

st.set_page_config(page_title="Student Dropout Prediction", page_icon="🎓", layout="wide")

LABEL_MAP = {1: "🔴 Dropout", 0: "🟢 Enrolled"}


# ============== MODEL LOADING (cached) ==============
@st.cache_resource
def load_models(base_dir: Path):
    """Load all .pkl artifacts once and cache them."""
    d = {}
    d["feature_names"] = pickle.load(open(base_dir / "feature_names.pkl", "rb"))
    d["label_mapping"] = pickle.load(open(base_dir / "label_mapping.pkl", "rb"))
    d["feature_meta"] = pickle.load(open(base_dir / "feature_meta.pkl", "rb"))
    d["scaler"] = pickle.load(open(base_dir / "scaler.pkl", "rb"))
    d["nystroem"] = pickle.load(open(base_dir / "nystroem.pkl", "rb"))
    d["decision_tree"] = pickle.load(open(base_dir / "decision_tree.pkl", "rb"))
    d["linear_svm"] = pickle.load(open(base_dir / "linear_svm.pkl", "rb"))
    d["rbf_svm"] = pickle.load(open(base_dir / "rbf_svm.pkl", "rb"))
    for key in ["tree_metrics", "linear_svm_metrics", "rbf_svm_metrics",
                "feature_importances", "training_summary"]:
        p = base_dir / f"{key}.pkl"
        d[key] = pickle.load(open(p, "rb")) if p.exists() else ({} if key.endswith("_metrics") else None)
    return d


def predict(models, X, use={"decision_tree": True, "linear_svm": True, "rbf_svm": True}):
    """Run the selected models on X (n_samples, n_features) -> dict of predictions."""
    X = np.asarray(X, dtype=np.float32)
    scaler = models["scaler"]
    x_s = scaler.transform(X)
    x_r = models["nystroem"].transform(x_s)

    res = {}
    if use["decision_tree"]:
        res["decision_tree"] = models["decision_tree"].predict(X)
        try:
            res["decision_tree_proba"] = models["decision_tree"].predict_proba(X)
        except Exception:
            res["decision_tree_proba"] = None
    if use["linear_svm"]:
        res["linear_svm"] = models["linear_svm"].predict(x_s)
    if use["rbf_svm"]:
        res["rbf_svm"] = models["rbf_svm"].predict(x_r)

    # majority vote over whichever models are active
    votes = np.column_stack([res[k] for k in ["decision_tree", "linear_svm", "rbf_svm"] if use[k]])
    res["majority"] = (votes.sum(axis=1) >= (votes.shape[1] + 1) / 2).astype(int)
    res["n_voting"] = int(votes.shape[1])
    return res


def group_features(fnames, float_cols):
    """Group features into logical sections for the form."""
    float_set = set(float_cols)
    groups = {"Demographics": [], "Application": [], "Academics": [], "Background": [],
              "Economic": [], "Curricular 1st Sem": [], "Curricular 2nd Sem": [], "Other": []}
    for f in fnames:
        fl = f.lower()
        if "marital" in fl:
            groups["Demographics"].append(f)
        elif "application" in fl:
            groups["Application"].append(f)
        elif "course" in fl or "daytime" in fl or "previous qualification" in fl:
            groups["Academics"].append(f)
        elif any(k in fl for k in ["nacionality", "nationality", "mother", "father", "age", "admission"]):
            groups["Background"].append(f)
        elif "unemployment" in fl or "inflation" in fl or "gdp" in fl:
            groups["Economic"].append(f)
        elif "curricular units 1st" in fl:
            groups["Curricular 1st Sem"].append(f)
        elif "curricular units 2nd" in fl:
            groups["Curricular 2nd Sem"].append(f)
        else:
            groups["Other"].append(f)
    return groups


def default_value(feat, meta):
    """Safe default for an input: column median (fallback mean, then 0)."""
    names = meta.get("feature_names", [])
    if feat in names:
        i = names.index(feat)
        med = float(meta.get("medians", [0.0])[i])
        if med == med and med != 0.0:
            return med
        return float(meta.get("means", [0.0])[i])
    return 0.0


def is_float_feature(feat, meta):
    return feat in set(meta.get("float_columns", []))


# ============== MAIN UI ==============
def main():
    st.title("🎓 Student Dropout Prediction")
    st.write("Decision Tree + Linear SVM + RBF Kernel SVM, majority-vote ensemble. "
             "Enter a student, upload a CSV, or explore what the model learned.")

    if MODEL_DIR is None:
        st.error(
            "No model files found. Download `student_dropout_models.zip` from Colab, "
            "unzip it next to `streamlit_app.py` (creating a `models/` folder), then re-run.\n\n"
            f"Looked in: `{LOCAL_MODEL_DIR}`"
        )
        return

    missing = [f for f in REQUIRED_FILES if not (MODEL_DIR / f).exists()]
    if missing:
        st.error(
            f"Missing model files in `{MODEL_DIR}`:\n- " + "\n- ".join(missing) +
            "\n\nRe-run the Colab training notebook and re-download the zip."
        )
        return

    models = load_models(MODEL_DIR)
    fnames = models["feature_names"]
    meta = models["feature_meta"]
    names = {"decision_tree": "Decision Tree", "linear_svm": "Linear SVM", "rbf_svm": "RBF SVM"}

    # ---------- SIDEBAR: performance + ensemble config ----------
    st.sidebar.header("📊 Model Performance (Test Set)")
    tm, lm, rm = models["tree_metrics"], models["linear_svm_metrics"], models["rbf_svm_metrics"]
    st.sidebar.markdown("**Decision Tree**")
    st.sidebar.metric("Train", f"{tm.get('train_accuracy', float('nan')):.4f}")
    st.sidebar.metric("Test", f"{tm.get('test_accuracy', float('nan')):.4f}")
    st.sidebar.metric("Test F1", f"{tm.get('test_f1', float('nan')):.4f}")
    st.sidebar.markdown("**Linear SVM**")
    st.sidebar.metric("Train", f"{lm.get('train_accuracy', float('nan')):.4f}")
    st.sidebar.metric("Test", f"{lm.get('test_accuracy', float('nan')):.4f}")
    st.sidebar.markdown("**RBF Kernel SVM**")
    st.sidebar.metric("Train", f"{rm.get('train_accuracy', float('nan')):.4f}")
    st.sidebar.metric("Test", f"{rm.get('test_accuracy', float('nan')):.4f}")

    st.sidebar.divider()
    st.sidebar.header("🧩 Ensemble")
    use_dt = st.sidebar.checkbox("Decision Tree", value=True)
    use_lin = st.sidebar.checkbox("Linear SVM", value=True)
    use_rbf = st.sidebar.checkbox("RBF Kernel SVM", value=True)
    use = {"decision_tree": use_dt, "linear_svm": use_lin, "rbf_svm": use_rbf}
    if not any(use.values()):
        st.sidebar.warning("Select at least one model to predict.")
        use = {"decision_tree": True, "linear_svm": False, "rbf_svm": False}

    tabs = st.tabs(["📝 Single Student", "📋 CSV Batch", "📈 Feature Importance", "ℹ️ About"])

    # ============ TAB 1: SINGLE INPUT ============
    with tabs[0]:
        st.subheader("Enter Student Data")
        st.caption("Fields default to the training-set median. Edit only what you know — the model handles the rest.")

        groups = group_features(fnames, meta.get("float_columns", []))
        user_values = {}
        for group_name, feats in groups.items():
            if not feats:
                continue
            with st.expander(f"📂 {group_name} ({len(feats)} fields)",
                            expanded=(group_name in ("Demographics", "Application", "Academics"))):
                for row in range(0, len(feats), 4):
                    cols = st.columns(4)
                    for i, feat in enumerate(feats[row:row + 4]):
                        with cols[i]:
                            dv = default_value(feat, meta)
                            if is_float_feature(feat, meta):
                                # no hard bounds: economic fields (GDP, inflation,
                                # unemployment) can be negative; grades are 0-20.
                                # The median default keeps this safe for anything left blank.
                                user_values[feat] = st.number_input(
                                    feat, min_value=None, max_value=None,
                                    value=float(dv), step=0.1, format="%.1f",
                                    key=f"v_{feat}",
                                )
                            else:
                                mn = 0 if "unemployment" in feat.lower() else 0
                                mx = 100000 if "course" in feat.lower() else 100
                                user_values[feat] = st.number_input(
                                    feat, min_value=mn, max_value=mx,
                                    value=int(round(dv)), step=1,
                                    key=f"v_{feat}",
                                )
        for f in fnames:  # fill any not rendered (safety)
            user_values.setdefault(f, default_value(f, meta))

        x1, x2 = st.columns([1, 3])
        with x1:
            go = st.button("🔮 Predict", type="primary", use_container_width=True,
                          disabled=not any(use.values()))
        if go:
            X_single = np.array([user_values[f] for f in fnames], dtype=np.float32).reshape(1, -1)
            t0 = time.time()
            res = predict(models, X_single, use)
            elapsed = (time.time() - t0) * 1000

            st.subheader(f"Result ({elapsed:.0f} ms)")
            active = [k for k in ["decision_tree", "linear_svm", "rbf_svm"] if use[k]]
            names = {"decision_tree": "Decision Tree", "linear_svm": "Linear SVM", "rbf_svm": "RBF SVM"}
            cols = st.columns(len(active) + 1)
            for i, k in enumerate(active):
                cols[i].subheader(names[k])
                cols[i].write(LABEL_MAP[int(res[k][0])])
                if k == "decision_tree" and res.get("decision_tree_proba") is not None:
                    cols[i].progress(float(res["decision_tree_proba"][0][1]),
                                     text=f"P(Dropout) = {res['decision_tree_proba'][0][1]:.4f}")
            last = cols[len(active)]
            last.subheader("Majority Vote")
            votes = [int(res[k][0]) for k in active]
            agree = votes.count(int(res["majority"][0]))
            last.markdown(f"### {LABEL_MAP[int(res['majority'][0])]}")
            last.caption(f"{agree}/{len(active)} models agree")

        with st.expander("📋 Input Data (for reference)", expanded=False):
            st.dataframe(pd.DataFrame([user_values])[fnames])

    # ============ TAB 2: CSV BATCH ============
    with tabs[1]:
        st.subheader("Batch Prediction from CSV")
        st.write("Upload a CSV with the same column headers as the training dataset. "
                 "`Target` (if present) is ignored — only feature columns are used.")

        uploaded = st.file_uploader("CSV file", type=["csv"])
        if uploaded:
            try:
                csv_df = pd.read_csv(uploaded)
                csv_df.columns = csv_df.columns.str.strip()
                missing = [f for f in fnames if f not in csv_df.columns]
                if missing:
                    st.warning(f"Missing {len(missing)} columns: `{', '.join(missing[:10])}`"
                               f"{'…' if len(missing) > 10 else ''}")
                else:
                    n = len(csv_df)
                    st.write(f"Loaded **{n:,}** rows across {len(fnames)} features.")
                    if st.button("⚡ Run Batch Prediction", disabled=not any(use.values())):
                        X_batch = csv_df[fnames].fillna(0).astype(np.float32).to_numpy()
                        t0 = time.time()
                        res = predict(models, X_batch, use)
                        elapsed = time.time() - t0

                        out = pd.DataFrame({"Majority Vote": res["majority"]})
                        for k in ["decision_tree", "linear_svm", "rbf_svm"]:
                            if use[k]:
                                out[names[k]] = res[k]
                        out["Label"] = out["Majority Vote"].map(LABEL_MAP).str.replace("🔴 ", "").str.replace("🟢 ", "")
                        if "decision_tree" in out and res.get("decision_tree_proba") is not None:
                            out["P(Dropout)"] = res["decision_tree_proba"][:, 1]

                        st.success(f"Processed {n:,} rows in {elapsed:.2f}s")
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Dropout", f"{int((out['Label'] == 'Dropout').sum()):,}")
                        c2.metric("Enrolled", f"{int((out['Label'] == 'Enrolled').sum()):,}")
                        if "Target" in csv_df.columns:
                            acc = float((out["Label"] == csv_df["Target"].astype(str).str.strip()).mean())
                            c3.metric("Accuracy vs Target", f"{acc:.4f}")

                        st.dataframe(out, use_container_width=True, height=400)
                        st.download_button("⬇️ Download Results",
                                           out.to_csv(index=False).encode(),
                                           file_name="predictions.csv", mime="text/csv")
            except Exception as e:
                st.error(f"Error: {e}")

    # ============ TAB 3: FEATURE IMPORTANCE ============
    with tabs[2]:
        st.subheader("Top Feature Importances (Decision Tree)")
        imp = models.get("feature_importances")
        if imp is not None and len(imp) > 0:
            top = imp.head(15)
            try:
                import plotly.express as px
                fig = px.bar(x=top.values, y=top.index, orientation="h",
                              labels={"value": "Importance", "y": "Feature"},
                              color_discrete_sequence=["#2196F3"])
                fig.update_layout(height=450, margin=dict(l=250, r=20, t=50, b=40))
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                st.bar_chart(top, use_container_width=True)
        else:
            st.info("No feature importance data saved.")

    # ============ TAB 4: ABOUT ============
    with tabs[3]:
        st.markdown("""
### Models
| Model | Description |
|---|---|
| **Decision Tree** | `max_depth=15` — interpretable, trained on the full training split |
| **Linear SVM** | SGD hinge loss, streaming over the full training set; features standardised |
| **RBF Kernel SVM** | Nystroem RBF approximation (300 components) + SGD hinge loss |

### Preprocessing
- **StandardScaler** — fit on all training rows (streaming `partial_fit`)
- **Nystroem (RBF, gamma=1/d, 300 components)** — fit on a 20K-row sample of scaled training rows

### Inference
Each active model votes; the majority determines the final label. Toggle models in the sidebar
to see how the ensemble changes.
""")
        ts = models.get("training_summary") or {}
        st.caption(
            f"Models from `{MODEL_DIR}`  |  {len(fnames)} features  |  "
            f"trained {ts.get('saved_at', '?')}  |  train={ts.get('n_train', '?'):,}, test={ts.get('n_test', '?'):,}"
        )


if __name__ == "__main__":
    main()
