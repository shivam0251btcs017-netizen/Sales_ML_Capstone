import sys
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from preprocessing import clean_dataset, make_feature_frame
from modeling import (train_classifiers, train_regressors,
                      tune_random_forest_classifier, tune_random_forest_regressor)
from model_store import (load_training_artifacts, model_feature_mismatch,
                         save_training_artifacts)

st.set_page_config(page_title="Sales Intelligence", page_icon="📈", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #f5f7fb; color: #172033; }
    [data-testid="stSidebar"] { background: #101b33; }
    [data-testid="stSidebar"] * { color: #e8eefb; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { color: #e8eefb; }
    [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e5eaf3; border-radius: 14px;
        padding: 18px 20px; box-shadow: 0 4px 16px rgba(24, 39, 75, .05);
    }
    [data-testid="stMetricLabel"] { color: #69758b; }
    [data-testid="stMetricValue"] { color: #172033; }
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
        background: #ffffff; border: 1px solid #e5eaf3; border-radius: 14px;
        padding: 8px;
    }
    h1, h2, h3 { color: #172033; }
    div.stButton > button[kind="primary"] {
        background: #315efb; border: 0; border-radius: 9px; font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 📈 Sales Intelligence")
    st.caption("Machine learning workspace")
    st.divider()
    page = st.radio("Go to", ["Overview", "Upload & Data Audit", "Model Training",
                              "Predict New Deals", "Model Evaluation"])
    st.divider()
    st.caption("Sales analytics • Deal outcomes")

if "raw_df" not in st.session_state:
    st.session_state.raw_df = None
if "clean_df" not in st.session_state:
    st.session_state.clean_df = None
if "audit" not in st.session_state:
    st.session_state.audit = None
if "clf_models" not in st.session_state:
    st.session_state.clf_models = {}
if "reg_models" not in st.session_state:
    st.session_state.reg_models = {}
if "clf_results" not in st.session_state:
    st.session_state.clf_results = None
if "reg_results" not in st.session_state:
    st.session_state.reg_results = None
if "artifact_state" not in st.session_state:
    st.session_state.artifact_state = None
if "training_metadata" not in st.session_state:
    st.session_state.training_metadata = None
if "last_training_data" not in st.session_state:
    st.session_state.last_training_data = None


@st.cache_resource(show_spinner="Restoring saved models...")
def cached_training_artifacts(model_dir):
    return load_training_artifacts(model_dir)


if st.session_state.artifact_state is None:
    artifact_state = cached_training_artifacts(str(ROOT / "models"))
    st.session_state.artifact_state = artifact_state
    st.session_state.clf_models = artifact_state["models"]["classifier"]
    st.session_state.reg_models = artifact_state["models"]["regressor"]
    st.session_state.training_metadata = artifact_state["metadata"]
    st.session_state.last_training_data = artifact_state["training_data"]
    if artifact_state["metadata"] and not artifact_state["metadata"].get("legacy"):
        st.session_state.clf_results = pd.DataFrame(
            artifact_state["metadata"].get("classifier_results", [])
        )
        st.session_state.reg_results = pd.DataFrame(
            artifact_state["metadata"].get("regressor_results", [])
        )

def load_upload(uploaded):
    raw = pd.read_csv(uploaded)
    clean, audit = clean_dataset(raw)
    st.session_state.raw_df = raw
    st.session_state.clean_df = clean
    st.session_state.audit = audit


def persist_training_run(dataset_rows, training_data, feature_columns):
    metadata = save_training_artifacts(
        st.session_state.clf_models,
        st.session_state.reg_models,
        st.session_state.clf_results,
        st.session_state.reg_results,
        dataset_rows,
        training_data,
        feature_columns,
        ROOT / "models",
    )
    st.session_state.training_metadata = metadata
    st.session_state.last_training_data = training_data.copy()
    st.session_state.artifact_state = {
        "models": {
            "classifier": st.session_state.clf_models,
            "regressor": st.session_state.reg_models,
        },
        "metadata": metadata,
        "training_data": st.session_state.last_training_data,
        "status": "saved",
        "issues": [],
    }
    cached_training_artifacts.clear()


st.markdown("# Sales performance")
st.caption("A practical view of deal outcomes, revenue, and model performance.")
if st.session_state.clean_df is None:
    default_path = ROOT / "data" / "sales_deals_revenue.csv"
    if default_path.exists():
        try:
            load_upload(default_path)
        except (OSError, pd.errors.ParserError, UnicodeError, ValueError) as error:
            st.error(f"Could not load the supplied dataset: {error}")

for issue in st.session_state.artifact_state["issues"]:
    st.warning(issue)

if page == "Overview":
    if st.session_state.clean_df is None:
        st.info("Upload a sales CSV from **Upload & Data Audit** to explore the dashboard.")
    else:
        df = st.session_state.clean_df
        total = len(df)
        won = int((df["deal_won"] == 1).sum()) if "deal_won" in df else 0
        lost = int((df["deal_won"] == 0).sum()) if "deal_won" in df else 0
        revenue = float(df["final_deal_revenue"].sum()) if "final_deal_revenue" in df else 0
        a, b, c, d = st.columns(4)
        a.metric("Deals analyzed", f"{total:,}")
        b.metric("Deals won", f"{won:,}", f"{won / total:.1%} win rate" if total else None)
        c.metric("Deals lost", f"{lost:,}")
        d.metric("Realized revenue", f"${revenue:,.0f}" if "final_deal_revenue" in df else "—")
        chart_columns = st.columns([1, 1.5])
        if "deal_won" in df:
            chart = df["deal_won"].map({1:"Won",0:"Lost"}).value_counts().rename_axis("Outcome").reset_index(name="Deals")
            fig = px.pie(chart, names="Outcome", values="Deals", hole=0.62,
                         color="Outcome", color_discrete_map={"Won": "#315efb", "Lost": "#aeb9cc"})
            fig.update_layout(title="Deal outcomes", margin=dict(t=55, b=15, l=15, r=15),
                              legend_title_text="", paper_bgcolor="white")
            chart_columns[0].plotly_chart(fig, width="stretch")
        if "final_deal_revenue" in df and "industry" in df:
            revenue_by_industry = (df.groupby("industry", as_index=False)["final_deal_revenue"]
                                   .sum().sort_values("final_deal_revenue", ascending=False))
            fig = px.bar(revenue_by_industry, x="industry", y="final_deal_revenue",
                         title="Realized revenue by industry",
                         labels={"industry": "Industry", "final_deal_revenue": "Revenue"},
                         color_discrete_sequence=["#315efb"])
            fig.update_layout(margin=dict(t=55, b=15, l=15, r=15),
                              paper_bgcolor="white", xaxis_title=None)
            chart_columns[1].plotly_chart(fig, width="stretch")

        metadata = st.session_state.training_metadata or {}
        model_count = len(st.session_state.clf_models) + len(st.session_state.reg_models)
        st.markdown("### Model workspace")
        if metadata.get("legacy"):
            st.warning(
                f"Found {model_count} older saved model files, but their feature schema does not "
                "match the current pipeline and their training metrics were not saved. Train once "
                "to create a compatible saved run; the dashboard will restore it automatically next time."
            )
        elif metadata:
            last_run = pd.to_datetime(metadata["trained_at"], utc=True).strftime("%b %d, %Y at %H:%M UTC")
            left, right = st.columns([1, 2])
            left.metric("Last training run", last_run)
            right.metric("Saved models", f"{model_count}", f"{metadata.get('dataset_rows', 0):,} training rows")
            st.caption(
                "Classifiers: " + (", ".join(st.session_state.clf_models) or "none")
                + " · Regressors: " + (", ".join(st.session_state.reg_models) or "none")
            )
            if st.session_state.clf_results is not None and not st.session_state.clf_results.empty:
                best = st.session_state.clf_results.iloc[0]
                st.success(f"Top classifier: {best['Model']} · F1 {best['F1']:.3f}")
            if st.session_state.reg_results is not None and not st.session_state.reg_results.empty:
                best = st.session_state.reg_results.iloc[0]
                st.success(f"Top revenue model: {best['Model']} · R² {best['R²']:.3f}")
        else:
            st.info("No saved training run yet. Train and save your models once to enable prediction.")
        if st.session_state.clf_results is not None or st.session_state.reg_results is not None:
            st.markdown("#### Last saved model results")
            classifier_column, regressor_column = st.columns(2)
            if st.session_state.clf_results is not None and not st.session_state.clf_results.empty:
                classifier_column.markdown("**Win/loss classification**")
                classifier_column.dataframe(st.session_state.clf_results, width="stretch", hide_index=True)
            if st.session_state.reg_results is not None and not st.session_state.reg_results.empty:
                regressor_column.markdown("**Revenue forecasting**")
                regressor_column.dataframe(st.session_state.reg_results, width="stretch", hide_index=True)
        if st.session_state.last_training_data is not None:
            training_data = st.session_state.last_training_data
            st.markdown("#### Data used by the last training run")
            st.caption(
                f"Saved training snapshot · {len(training_data):,} rows · "
                f"{training_data.shape[1]:,} columns"
            )
            st.dataframe(training_data.head(10), width="stretch", hide_index=True)
            with st.expander("Inspect or download the full training dataset"):
                st.dataframe(training_data, width="stretch", hide_index=True)
                st.download_button(
                    "Download saved training data",
                    training_data.to_csv(index=False).encode("utf-8"),
                    "sales_training_data.csv",
                    "text/csv",
                )

elif page == "Upload & Data Audit":
    st.subheader("Upload & data audit")
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    col1, col2 = st.columns(2)
    with col1:
        if uploaded and st.button("Upload and audit CSV", type="primary"):
            try:
                load_upload(uploaded)
                st.success("Dataset loaded and initial cleaning completed.")
            except Exception as e:
                st.error(f"Could not read this CSV: {e}")
    with col2:
        if st.button("Use supplied project dataset"):
            try:
                load_upload(ROOT / "data" / "sales_deals_revenue.csv")
                st.success("Supplied dataset loaded.")
            except Exception as e:
                st.error(str(e))
    if st.session_state.raw_df is not None:
        raw, df, audit = st.session_state.raw_df, st.session_state.clean_df, st.session_state.audit
        x1,x2,x3 = st.columns(3)
        x1.metric("Original rows", f"{audit['original_rows']:,}")
        x2.metric("Duplicate rows", f"{audit['duplicate_rows']:,}")
        x3.metric("Rows after deduplication", f"{audit['cleaned_rows']:,}")
        st.markdown("#### Original data preview")
        st.dataframe(raw.head(20), width="stretch")
        st.markdown("#### Missing values before cleaning")
        missing = pd.Series(audit["missing_by_column"], name="Missing values").to_frame()
        missing["Percent"] = (missing["Missing values"] / len(raw) * 100).round(2)
        st.dataframe(missing.sort_values("Missing values", ascending=False), width="stretch")
        st.markdown("#### Cleaned data preview")
        st.dataframe(df.head(20), width="stretch")
        st.download_button("Download cleaned dataset", df.to_csv(index=False).encode("utf-8"),
                           "sales_cleaned.csv", "text/csv")

elif page == "Model Training":
    st.subheader("Model training")
    df = st.session_state.clean_df
    if df is None:
        st.warning("Upload or load the dataset first.")
    else:
        st.info("Training uses a stratified split for classification and a standard random split for regression.")
        if st.button("Train all classification and regression models", type="primary"):
            try:
                with st.spinner("Training models. This may take a few minutes..."):
                    Xc, yc = make_feature_frame(df, "deal_won")
                    Xr, yr = make_feature_frame(df, "final_deal_revenue")
                    st.session_state.clf_results, st.session_state.clf_models, clf_split = train_classifiers(Xc, yc)
                    st.session_state.reg_results, st.session_state.reg_models, reg_split = train_regressors(Xr, yr)
                    st.session_state.clf_split = clf_split
                    st.session_state.reg_split = reg_split
                    persist_training_run(len(df), df, Xc.columns.tolist())
                st.success("Training completed and saved. Models and results will be restored automatically.")
            except Exception as e:
                st.error(f"Training or saving failed: {e}")
        if st.session_state.clf_results is not None:
            st.markdown("#### Classification comparison")
            st.dataframe(st.session_state.clf_results, width="stretch", hide_index=True)
            fig = px.bar(st.session_state.clf_results, x="Model", y="F1",
                         title="Classifier F1 comparison", color_discrete_sequence=["#315efb"])
            st.plotly_chart(fig, width="stretch")
        if st.session_state.reg_results is not None:
            st.markdown("#### Regression comparison")
            st.dataframe(st.session_state.reg_results, width="stretch", hide_index=True)
            fig = px.bar(st.session_state.reg_results, x="Model", y="R²",
                         title="Regressor R² comparison", color_discrete_sequence=["#13a88a"])
            st.plotly_chart(fig, width="stretch")
        if (st.session_state.clf_results is not None
                and "clf_split" in st.session_state
                and st.button("Tune best Random Forest models")):
            try:
                with st.spinner("Running cross-validated GridSearchCV..."):
                    Xct, _, yct, _ = st.session_state.clf_split
                    Xrt, _, yrt, _ = st.session_state.reg_split
                    gc = tune_random_forest_classifier(Xct, yct)
                    gr = tune_random_forest_regressor(Xrt, yrt)
                    st.session_state.clf_models["Tuned Random Forest"] = gc.best_estimator_
                    st.session_state.reg_models["Tuned Random Forest"] = gr.best_estimator_
                    persist_training_run(len(df), df, Xct.columns.tolist())
                st.success(f"Classifier best parameters: {gc.best_params_}")
                st.write(f"Classifier CV F1: {gc.best_score_:.4f}")
                st.success(f"Regressor best parameters: {gr.best_params_}")
                st.write(f"Regressor CV R²: {gr.best_score_:.4f}")
            except Exception as e:
                st.error(f"Model tuning or saving failed: {e}")
        if (st.session_state.training_metadata
                and not st.session_state.training_metadata.get("legacy")):
            st.caption("The most recent training run is saved locally and will load automatically on future visits.")

elif page == "Predict New Deals":
    st.subheader("Predict new deals")
    if not st.session_state.clf_models or not st.session_state.reg_models:
        st.warning("Train models first. Then upload a CSV containing new deal rows with the same input columns.")
    else:
        if st.session_state.artifact_state["status"] == "legacy":
            st.warning(
                "These legacy models use a different feature schema. Train and save a compatible "
                "run before generating predictions."
            )
        pred_file = st.file_uploader("Upload new deals CSV (without target columns)", type=["csv"], key="pred_csv")
        if pred_file:
            new_df = pd.read_csv(pred_file)
            from preprocessing import ID_COLUMNS, CLASS_TARGET, REG_TARGET
            prepared_df, _ = clean_dataset(new_df, drop_duplicates=False)
            Xnew = prepared_df.drop(
                columns=[c for c in ID_COLUMNS + [CLASS_TARGET, REG_TARGET] if c in prepared_df],
                errors="ignore",
            )
            clf_name = st.selectbox("Classification model", list(st.session_state.clf_models))
            reg_name = st.selectbox("Regression model", list(st.session_state.reg_models))
            clf_missing, _ = model_feature_mismatch(st.session_state.clf_models[clf_name], Xnew.columns)
            reg_missing, _ = model_feature_mismatch(st.session_state.reg_models[reg_name], Xnew.columns)
            if clf_missing or reg_missing:
                st.error(
                    "The selected saved models were trained with a different feature set. "
                    "Train and save a compatible model run before predicting."
                )
                if clf_missing:
                    st.caption(f"Classifier missing features: {', '.join(clf_missing)}")
                if reg_missing:
                    st.caption(f"Regressor missing features: {', '.join(reg_missing)}")
            elif st.button("Generate predictions", type="primary"):
                try:
                    out = new_df.copy()
                    cm = st.session_state.clf_models[clf_name]
                    rm = st.session_state.reg_models[reg_name]
                    out["predicted_deal_outcome"] = pd.Series(
                        cm.predict(Xnew), index=out.index
                    ).map({1:"Won",0:"Lost"})
                    if hasattr(cm, "predict_proba"):
                        out["win_probability"] = cm.predict_proba(Xnew)[:, 1]
                    out["predicted_final_revenue"] = rm.predict(Xnew)
                    st.dataframe(out, width="stretch", hide_index=True)
                    st.download_button("Download predictions", out.to_csv(index=False).encode("utf-8"),
                                       "sales_predictions.csv", "text/csv")
                except Exception as e:
                    st.error(f"Prediction failed. Check that the uploaded file has the same feature columns as training data. Details: {e}")

elif page == "Model Evaluation":
    st.subheader("Model evaluation")
    if st.session_state.clf_results is not None:
        st.markdown("#### Classification metrics")
        st.dataframe(st.session_state.clf_results, width="stretch")
        st.caption("Project target: Accuracy ≥ 0.80, ROC-AUC ≥ 0.76, F1 ≥ 0.75.")
    else:
        st.info("Train classification models to see metrics.")
    if st.session_state.reg_results is not None:
        st.markdown("#### Regression metrics")
        st.dataframe(st.session_state.reg_results, width="stretch")
        st.caption("Project target: R² ≥ 0.65, RMSE ≤ 60,000.")
    else:
        st.info("Train regression models to see metrics.")
