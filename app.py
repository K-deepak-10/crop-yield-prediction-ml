
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
st.set_page_config(page_title="CropYield | Prediction Studio", page_icon="🌾", layout="wide", initial_sidebar_state="expanded")

CROPS = ["Rice, paddy", "Wheat", "Potatoes", "Soybeans", "Sweet potatoes", "Sorghum"]
REQUIRED = ["Area", "Item", "Year", "hg/ha_yield", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"]
FEATURES = ["Item", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"]
NUMERIC = ["average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"]
TARGET = "hg/ha_yield"
DATA_PATH = Path(__file__).parent / "data" / "yield_df.csv"

st.markdown("""
<style>
:root { --ink:#16352c; --muted:#61756d; --leaf:#287653; --soft:#eff7f1; }
.block-container {padding-top:1.6rem; padding-bottom:3rem; max-width:1450px;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#f2f8f2 0%,#f8fbf8 100%);}
.hero {padding:2rem 2.2rem;border-radius:22px;background:linear-gradient(120deg,#153d31,#287653);color:white;margin-bottom:1.2rem;}
.hero h1 {font-size:2.3rem;line-height:1.15;margin:0 0 .5rem 0;color:white;}
.hero p {font-size:1.05rem;opacity:.92;margin:0;max-width:850px;}
.kicker {text-transform:uppercase;letter-spacing:.14em;font-size:.76rem;font-weight:700;color:#bfe6ca;margin-bottom:.6rem;}
.note {background:#f2f8f3;border-left:4px solid #287653;padding: .85rem 1rem;border-radius:8px;color:#294b3d;}
.small-muted {color:#61756d;font-size:.9rem;}
</style>
""", unsafe_allow_html=True)

def read_data(uploaded):
    if uploaded is not None:
        return pd.read_csv(uploaded)
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None

def validate_data(df):
    missing = sorted(set(REQUIRED) - set(df.columns))
    if missing:
        raise ValueError("Required columns missing: " + ", ".join(missing))
    df = df.copy()
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    return df

def prepare_data(raw):
    df = raw.drop_duplicates().copy()
    india = df[df["Area"].astype(str).str.strip().eq("India")].copy()
    selected = india[india["Item"].isin(CROPS)].copy()
    if selected.empty:
        raise ValueError("No India records for the six crops used in this notebook were found.")
    outlier_cols = [TARGET, "pesticides_tonnes"]
    q1, q3 = selected[outlier_cols].quantile(.25), selected[outlier_cols].quantile(.75)
    iqr = q3 - q1
    mask = ((selected[outlier_cols] < (q1 - 1.5 * iqr)) | (selected[outlier_cols] > (q3 + 1.5 * iqr))).any(axis=1)
    clean = selected.loc[~mask].dropna(subset=FEATURES + [TARGET]).copy()
    return df, india, selected, clean, int(mask.sum())

def train_models(clean, tune=True):
    X, y = clean[FEATURES].copy(), clean[TARGET].astype(float).copy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.20, random_state=42)
    def make_preprocessor():
        return ColumnTransformer([
            ("crop", OneHotEncoder(handle_unknown="ignore"), ["Item"]),
            ("numeric", StandardScaler(), NUMERIC),
        ])
    estimators = {
        "Linear Regression (baseline)": LinearRegression(),
        "KNN (initial)": KNeighborsRegressor(n_neighbors=5),
        "Gradient Boosting (initial)": GradientBoostingRegressor(n_estimators=100, learning_rate=.1, min_samples_split=2, random_state=42),
    }
    fitted, rows = {}, []
    for name, estimator in estimators.items():
        pipe = Pipeline([("preprocessor", make_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
    tuning_info = []
    if tune:
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        spaces = {
            "KNN (tuned)": (KNeighborsRegressor(), {"model__n_neighbors":[3,5,7,9],"model__weights":["uniform","distance"],"model__p":[1,2]}),
            "Gradient Boosting (tuned)": (GradientBoostingRegressor(random_state=42), {"model__n_estimators":[100,150],"model__learning_rate":[.1,.5],"model__max_depth":[2,3],"model__min_samples_split":[2],"model__min_samples_leaf":[1]}),
        }
        for name, (est, grid) in spaces.items():
            pipe = Pipeline([("preprocessor", make_preprocessor()), ("model", est)])
            search = GridSearchCV(pipe, grid, scoring="neg_mean_absolute_error", cv=cv, n_jobs=-1, refit=True, return_train_score=True)
            search.fit(X_train, y_train)
            fitted[name] = search.best_estimator_
            tuning_info.append({"Model": name, "Best CV MAE (t/ha)": -search.best_score_/10000, "Best parameters": str(search.best_params_)})
    predictions = {}
    for name, model in fitted.items():
        pred = model.predict(X_test)
        predictions[name] = pred
        r2_value = r2_score(y_test, pred) * 100

        rows.append({
            "Model": name,
            "MAE (t/ha)": mean_absolute_error(y_test, pred) / 10000,
            "RMSE (t/ha)": np.sqrt(mean_squared_error(y_test, pred)) / 10000,
            "R² Score (%)": r2_value
        })
    return {"models":fitted, "results":pd.DataFrame(rows).sort_values("MAE (t/ha)"),
            "X_test":X_test, "y_test":y_test, "predictions":predictions,
            "tuning":pd.DataFrame(tuning_info), "train_rows":len(X_train), "test_rows":len(X_test)}

def get_bundle():
    uploaded = st.session_state.get("data_upload")
    raw = read_data(uploaded)
    if raw is None:
        return None
    raw = validate_data(raw)
    full, india, selected, clean, outliers = prepare_data(raw)
    return {"raw":raw, "full":full, "india":india, "selected":selected, "clean":clean, "outliers":outliers}

with st.sidebar:
    st.markdown("## 🌾 CropYield")
    st.caption("Crop Yield Prediction Studio")
    page = st.radio("NAVIGATION", ["Overview", "Dataset Explorer", "Model Lab", "Predict Yield", "About & Method"], label_visibility="visible")
    st.divider()
    st.markdown("**Dataset**")
    uploaded = st.file_uploader("Upload `yield_df.csv`", type=["csv"], key="data_upload", help="Use the CSV dataset required by the notebook.")
    st.caption("The notebook itself does not include the source CSV.")
    if st.button("Clear trained model cache", use_container_width=True):
        st.session_state.pop("trained_bundle", None)
        st.rerun()

try:
    bundle = get_bundle()
except Exception as e:
    bundle = None
    data_error = str(e)
else:
    data_error = None

def header(kicker, title, subtitle):
    st.markdown(f'<div class="hero"><div class="kicker">{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def require_data():
    if bundle is None:
        st.warning("Upload your `yield_df.csv` in the sidebar or place it at `data/yield_df.csv` to unlock dataset analysis, model training and predictions.")
        st.info("Expected columns include Area, Item, Year, hg/ha_yield, average_rain_fall_mm_per_year, pesticides_tonnes and avg_temp.")
        if data_error: st.error(data_error)
        st.stop()

if page == "Overview":
    header("MACHINE LEARNING • AGRICULTURE", "Understand your harvest. Predict with confidence.", "An interactive workspace based on your crop-yield notebook: explore India crop records, compare regression models, and estimate yield from weather and pesticide inputs.")
    c1,c2,c3 = st.columns(3)
    with c1: st.markdown("### 📚 Dataset Explorer"); st.write("Search, filter, and page through source records with crop-level summaries.")
    with c2: st.markdown("### 🧠 Model Lab"); st.write("Compare Linear Regression, KNN, and Gradient Boosting, including tuned models.")
    with c3: st.markdown("### 🌱 Yield Prediction"); st.write("Choose a crop, enter conditions, and get a yield estimate in hg/ha and t/ha.")
    if bundle:
        clean=bundle["clean"]
        cols=st.columns(4)
        cols[0].metric("Source rows", f"{len(bundle['raw']):,}")
        cols[1].metric("India rows", f"{len(bundle['india']):,}")
        cols[2].metric("Selected crop rows", f"{len(bundle['selected']):,}")
        cols[3].metric("Model-ready rows", f"{len(clean):,}")
        st.subheader("Selected crops in the notebook")
        counts=bundle["selected"]["Item"].value_counts().reindex(CROPS,fill_value=0).rename_axis("Crop").reset_index(name="Records")
        st.plotly_chart(px.bar(counts,x="Crop",y="Records",color="Records",color_continuous_scale="Greens",template="plotly_white"),use_container_width=True)
        st.caption("Preprocessing follows the notebook: remove duplicates, filter India and six crops, then apply the 1.5 × IQR rule to yield and pesticide usage.")
    else:
        st.markdown('<div class="note">Start by uploading the dataset in the left sidebar. The website uses the same feature definitions and preprocessing rules as the notebook.</div>', unsafe_allow_html=True)
        st.subheader("What you can do here")
        st.write("1. Browse the dataset page by page.  2. Train and compare the notebook's models.  3. Predict crop yield using the selected model.  4. Review the methodology and limitations.")
elif page == "Dataset Explorer":
    header("DATA • EXPLORE", "Dataset Explorer", "Browse source data, focus on the notebook's India crop subset, and inspect the model-ready records.")
    require_data()
    view=st.segmented_control("Dataset view", ["Source dataset","India records","Six selected crops","Model-ready data"], default="Six selected crops")
    mapping={"Source dataset":bundle["raw"],"India records":bundle["india"],"Six selected crops":bundle["selected"],"Model-ready data":bundle["clean"]}
    df=mapping[view]
    a,b,c=st.columns(3); a.metric("Rows",f"{len(df):,}"); b.metric("Columns",len(df.columns)); c.metric("Missing cells",f"{int(df.isna().sum().sum()):,}")
    with st.expander("Filter records", expanded=True):
        f1,f2,f3=st.columns([1,1,1])
        search=f1.text_input("Search all visible columns",placeholder="e.g. Wheat or India")
        if "Item" in df.columns:
            crop_options=sorted(df["Item"].dropna().astype(str).unique())
            crops=f2.multiselect("Crop filter",crop_options,default=[])
        else: crops=[]
        if "Year" in df.columns:
            years=pd.to_numeric(df["Year"],errors="coerce").dropna()
            if len(years): year_range=f3.slider("Year range",int(years.min()),int(years.max()),(int(years.min()),int(years.max())))
            else: year_range=None
        else: year_range=None
    filtered=df.copy()
    if search:
        mask=filtered.astype(str).apply(lambda col: col.str.contains(search,case=False,na=False)).any(axis=1); filtered=filtered[mask]
    if crops and "Item" in filtered: filtered=filtered[filtered["Item"].astype(str).isin(crops)]
    if year_range and "Year" in filtered:
        yr=pd.to_numeric(filtered["Year"],errors="coerce"); filtered=filtered[yr.between(*year_range)]
    st.caption(f"Showing {len(filtered):,} filtered rows · {view}")
    page_size=st.selectbox("Rows per page",[10,25,50,100],index=1)
    total_pages=max(1,int(np.ceil(len(filtered)/page_size)))
    current=st.number_input("Page",min_value=1,max_value=total_pages,value=1,step=1)
    start=(int(current)-1)*page_size
    st.dataframe(filtered.iloc[start:start+page_size],use_container_width=True,hide_index=True)
    st.caption(f"Page {current} of {total_pages} · rows {start+1 if len(filtered) else 0}–{min(start+page_size,len(filtered))} of {len(filtered):,}")
    st.download_button("⬇ Download filtered CSV",filtered.to_csv(index=False).encode("utf-8"),file_name="crop_yield_filtered.csv",mime="text/csv")
    st.subheader("Column quality")
    quality=pd.DataFrame({"Column":df.columns,"Data type":[str(x) for x in df.dtypes],"Missing":[int(x) for x in df.isna().sum().values],"Unique":[int(df[x].nunique(dropna=True)) for x in df.columns]})
    st.dataframe(quality,use_container_width=True,hide_index=True)
    st.subheader("Quick visual analysis")
    if "Item" in df.columns:
        counts=df["Item"].value_counts().head(15).rename_axis("Crop").reset_index(name="Records")
        st.plotly_chart(px.bar(counts,x="Crop",y="Records",template="plotly_white",color_discrete_sequence=["#287653"]),use_container_width=True)
    if TARGET in df.columns:
        st.plotly_chart(px.histogram(df,x=TARGET,nbins=40,title="Yield distribution (hg/ha)",template="plotly_white",color_discrete_sequence=["#287653"]),use_container_width=True)
elif page == "Model Lab":
    header("MODELS • EVALUATE", "Model Lab", "Train the same regression families used in the notebook and compare held-out test performance.")
    require_data()
    st.markdown("**Training setup:** 80:20 random split · random state 42 · crop one-hot encoding · standardized numeric features.")
    tune=st.toggle("Run hyperparameter tuning (5-fold CV)",value=True,help="Tuning searches KNN and Gradient Boosting parameters. This can take a little longer.")
    if st.button("🚀 Train / refresh models",type="primary"):
        with st.spinner("Preparing data and fitting models. Hyperparameter tuning may take a few minutes..."):
            try: st.session_state["trained_bundle"]=train_models(bundle["clean"],tune=tune); st.session_state["trained_tune"]=tune
            except Exception as e: st.error(f"Training failed: {e}")
    trained=st.session_state.get("trained_bundle")
    if trained and st.session_state.get("trained_tune")==tune:
        results=trained["results"]
        best=results.iloc[0]
        m1,m2,m3,m4=st.columns(4)
        m1.metric("Best by test MAE",best["Model"])
        m2.metric("MAE",f'{best["MAE (t/ha)"]:.4f} t/ha')
        m3.metric("RMSE",f'{best["RMSE (t/ha)"]:.4f} t/ha')
        m4.metric("R²", f'{best["R² Score (%)"]:.6f}%')
        st.subheader("Held-out test results")
        st.dataframe(results.style.format({"MAE (t/ha)":"{:.4f}","RMSE (t/ha)":"{:.4f}","R² Score (%)":"{:.3f}"}),use_container_width=True,hide_index=True)
        st.plotly_chart(px.bar(results,x="Model",y="MAE (t/ha)",title="Model comparison · lower MAE is better",template="plotly_white",color="MAE (t/ha)",color_continuous_scale="Greens"),use_container_width=True)
        name=st.selectbox("Inspect actual vs predicted",list(trained["models"].keys()),index=list(trained["models"].keys()).index(best["Model"]))
        actual=np.asarray(trained["y_test"])/10000; pred=np.asarray(trained["predictions"][name])/10000
        fig=go.Figure(); fig.add_trace(go.Scatter(x=actual,y=pred,mode="markers",name="Test samples",marker=dict(color="#287653",opacity=.65)))
        lo=float(min(actual.min(),pred.min())); hi=float(max(actual.max(),pred.max()))
        fig.add_trace(go.Scatter(x=[lo,hi],y=[lo,hi],mode="lines",name="Ideal prediction",line=dict(dash="dash",color="#d97706")))
        fig.update_layout(title=f"Actual vs predicted · {name}",xaxis_title="Actual yield (t/ha)",yaxis_title="Predicted yield (t/ha)",template="plotly_white")
        st.plotly_chart(fig,use_container_width=True)
        residual=actual-pred
        fig2=px.scatter(x=pred,y=residual,labels={"x":"Predicted yield (t/ha)","y":"Residual (actual − predicted, t/ha)"},title="Residual analysis",template="plotly_white")
        fig2.add_hline(y=0,line_dash="dash",line_color="#d97706")
        st.plotly_chart(fig2,use_container_width=True)
        if not trained["tuning"].empty:
            st.subheader("Cross-validation tuning")
            st.dataframe(trained["tuning"],use_container_width=True,hide_index=True)
        st.download_button("⬇ Download model comparison",results.to_csv(index=False).encode("utf-8"),"model_comparison.csv","text/csv")
    else:
        st.info("Click **Train / refresh models** to fit models on the current model-ready dataset. The trained models stay available for the prediction page during this session.")
elif page == "Predict Yield":
    header("PREDICT • ESTIMATE", "Crop Yield Predictor", "Enter crop and environmental conditions to estimate yield using a model trained from the uploaded dataset.")
    require_data()
    trained=st.session_state.get("trained_bundle")
    if not trained:
        st.warning("Train models first in **Model Lab**. Predictions are generated by a fitted model, not a hard-coded estimate.")
        st.stop()
    clean=bundle["clean"]
    left,right=st.columns([1,1])
    with left:
        st.subheader("Input conditions")
        crop=st.selectbox("Crop type",CROPS,index=0)
        rain_min=max(0.0,float(clean["average_rain_fall_mm_per_year"].min())); rain_max=float(clean["average_rain_fall_mm_per_year"].max())
        pest_min=max(0.0,float(clean["pesticides_tonnes"].min())); pest_max=float(clean["pesticides_tonnes"].max())
        temp_min=float(clean["avg_temp"].min()); temp_max=float(clean["avg_temp"].max())
        rainfall=st.number_input("Annual rainfall (mm/year)",min_value=0.0,value=float(clean["average_rain_fall_mm_per_year"].median()),step=10.0)
        pesticides=st.number_input("Pesticide usage (tonnes)",min_value=0.0,value=float(clean["pesticides_tonnes"].median()),step=10.0)
        temperature=st.number_input("Average temperature (°C)",value=float(clean["avg_temp"].median()),step=0.5)
        model_name=st.selectbox("Prediction model",list(trained["models"].keys()),index=list(trained["models"].keys()).index(trained["results"].iloc[0]["Model"]))
        run=st.button("🌱 Predict yield",type="primary",use_container_width=True)
    with right:
        st.subheader("Prediction result")
        if run:
            row=pd.DataFrame([{"Item":crop,"average_rain_fall_mm_per_year":rainfall,"pesticides_tonnes":pesticides,"avg_temp":temperature}])
            val=float(trained["models"][model_name].predict(row[FEATURES])[0])
            st.metric("Estimated yield",f"{val:,.0f} hg/ha")
            st.metric("Converted yield",f"{val/10000:,.3f} tonnes/ha")
            st.caption(f"Model: {model_name}")
            if rainfall<rain_min or rainfall>rain_max or pesticides<pest_min or pesticides>pest_max or temperature<temp_min or temperature>temp_max:
                st.warning("One or more inputs are outside the model-ready training data range. Treat this estimate cautiously.")
            st.markdown('<div class="note">This is a model estimate based on historical records, not a guarantee of actual harvest. Local soil, irrigation, seed variety, and other factors are not included in the notebook features.</div>',unsafe_allow_html=True)
            st.download_button("Download prediction",pd.DataFrame([{"Crop":crop,"Rainfall (mm/year)":rainfall,"Pesticides (tonnes)":pesticides,"Temperature (°C)":temperature,"Model":model_name,"Predicted yield (hg/ha)":val,"Predicted yield (t/ha)":val/10000}]).to_csv(index=False).encode("utf-8"),"crop_yield_prediction.csv","text/csv")
        else:
            st.markdown("### Ready when you are")
            st.write("Choose the crop and enter rainfall, pesticide usage, and average temperature. The app uses the notebook's target unit conversion: 10,000 hg/ha = 1 t/ha.")
            st.caption(f"Model-ready training ranges: rainfall {rain_min:.1f}–{rain_max:.1f}, pesticide {pest_min:.1f}–{pest_max:.1f} tonnes, temperature {temp_min:.1f}–{temp_max:.1f} °C.")
elif page == "About & Method":
    header("PROJECT • METHODOLOGY", "About this application", "A web interface for the supplied Crop Yield Prediction notebook, keeping its data filters, features, model families, and evaluation approach.")
    st.subheader("Notebook workflow")
    steps=[("01","Load and validate","Check the required columns and remove an index-like Unnamed: 0 column if present."),
           ("02","Filter records","Keep India records for Rice, paddy; Wheat; Potatoes; Soybeans; Sweet potatoes; and Sorghum."),
           ("03","Clean outliers","Remove exact duplicates, then use the 1.5 × IQR rule on hg/ha_yield and pesticides_tonnes."),
           ("04","Build features","Use crop type, annual rainfall, pesticide usage, and average temperature. Year is not a model input."),
           ("05","Train and evaluate","Random 80:20 train-test split with seed 42; crop one-hot encoding and standardized numeric features."),
           ("06","Tune models","Optional five-fold CV grid search for KNN and Gradient Boosting, scored by negative MAE.")]
    for num,title,desc in steps:
        with st.container(border=True):
            st.markdown(f"**{num} · {title}**")
            st.write(desc)
    st.subheader("Models included")
    st.write("- Linear Regression (baseline)\n- K-Nearest Neighbors regression (initial and tuned)\n- Gradient Boosting regression (initial and tuned)")
    st.subheader("Important limitations")
    st.warning("The notebook uses a random split, so it does not prove future-year forecasting performance. A chronological holdout would be needed for that claim. Model scores may vary with data versions and cleaning.")
    st.caption("The notebook mentions approximate published-paper reference values; this app does not treat those figures as target scores or claim independent verification.")
    st.subheader("Expected dataset")
    st.code("data/yield_df.csv",language="text")
    st.write("Required columns: " + ", ".join(REQUIRED))
