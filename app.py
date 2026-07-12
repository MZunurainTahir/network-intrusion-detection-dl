import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os

st.set_page_config(page_title="Network Intrusion Detection", page_icon="🛡️", layout="wide")

MODEL_DIR = "models"

COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]


@st.cache_resource
def load_artifacts():
    import tensorflow as tf
    with open(f"{MODEL_DIR}/preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    with open(f"{MODEL_DIR}/isolation_forest.pkl", "rb") as f:
        iso_forest = pickle.load(f)
    autoencoder = tf.keras.models.load_model(f"{MODEL_DIR}/autoencoder.keras")
    with open(f"{MODEL_DIR}/thresholds_and_results.pkl", "rb") as f:
        thresholds = pickle.load(f)
    return preprocessor, iso_forest, autoencoder, thresholds


def score_dataframe(df, preprocessor, iso_forest, autoencoder):
    X = preprocessor.transform(df[COLUMN_NAMES])
    if hasattr(X, "toarray"):
        X = X.toarray()

    iso_scores = -iso_forest.decision_function(X)
    reconstructions = autoencoder.predict(X, verbose=0)
    ae_scores = np.mean(np.square(X - reconstructions), axis=1)
    return iso_scores, ae_scores


st.title("🛡️ Network Intrusion Detection")
st.caption(
    "Unsupervised anomaly detection on network traffic — Isolation Forest vs. Deep Autoencoder, "
    "both trained only on normal traffic (real NSL-KDD dataset)."
)

if not os.path.exists(f"{MODEL_DIR}/autoencoder.keras"):
    st.error("Model files not found. Make sure the `models/` folder is present next to app.py.")
    st.stop()

preprocessor, iso_forest, autoencoder, thresholds = load_artifacts()

st.sidebar.header("📊 Model Performance (test set)")
st.sidebar.metric("Isolation Forest AUC", f"{thresholds['iso_auc']:.3f}")
st.sidebar.metric("Isolation Forest Accuracy", f"{thresholds['iso_accuracy']:.1%}")
st.sidebar.divider()
st.sidebar.metric("Autoencoder AUC", f"{thresholds['ae_auc']:.3f}")
st.sidebar.metric("Autoencoder Accuracy", f"{thresholds['ae_accuracy']:.1%}")

tab1, tab2 = st.tabs(["📁 Score a CSV of connections", "🎛️ Try a single connection"])

with tab1:
    st.write(
        "Upload a CSV with the 41 standard NSL-KDD columns (no header row), or use the sample "
        "test file included in `dataset/KDDTest+.txt`."
    )
    uploaded_csv = st.file_uploader("Upload NSL-KDD-format CSV/TXT", type=["csv", "txt"])

    if uploaded_csv is not None:
        raw_df = pd.read_csv(uploaded_csv, header=None)
        n_cols = raw_df.shape[1]
        names = COLUMN_NAMES + ["label", "difficulty"][: max(0, n_cols - len(COLUMN_NAMES))]
        raw_df.columns = names[:n_cols]

        with st.spinner(f"Scoring {len(raw_df)} connections..."):
            iso_scores, ae_scores = score_dataframe(raw_df, preprocessor, iso_forest, autoencoder)

        result_df = raw_df.copy()
        result_df["iso_forest_score"] = iso_scores
        result_df["iso_forest_flag"] = (iso_scores >= thresholds["iso_threshold"]).map({True: "🚨 Attack", False: "✅ Normal"})
        result_df["autoencoder_score"] = ae_scores
        result_df["autoencoder_flag"] = (ae_scores >= thresholds["ae_threshold"]).map({True: "🚨 Attack", False: "✅ Normal"})

        c1, c2, c3 = st.columns(3)
        c1.metric("Total connections", len(result_df))
        c2.metric("Flagged by Isolation Forest", int((iso_scores >= thresholds["iso_threshold"]).sum()))
        c3.metric("Flagged by Autoencoder", int((ae_scores >= thresholds["ae_threshold"]).sum()))

        st.dataframe(
            result_df[["protocol_type", "service", "flag", "src_bytes", "dst_bytes",
                       "iso_forest_score", "iso_forest_flag", "autoencoder_score", "autoencoder_flag"]],
            use_container_width=True,
        )

        st.download_button(
            "⬇️ Download scored results as CSV",
            data=result_df.to_csv(index=False).encode("utf-8"),
            file_name="scored_connections.csv",
            mime="text/csv",
        )
    else:
        st.info("Upload a file to score. Tip: try `dataset/KDDTest+.txt` from the project folder.")

with tab2:
    st.write("Manually set a few key traffic features (the rest use typical defaults) and see how both models score it.")

    col1, col2, col3 = st.columns(3)
    with col1:
        protocol_type = st.selectbox("Protocol", ["tcp", "udp", "icmp"])
        service = st.selectbox("Service", ["http", "ftp_data", "private", "smtp", "other"])
        flag = st.selectbox("Flag", ["SF", "S0", "REJ", "RSTO", "RSTR"])
    with col2:
        src_bytes = st.number_input("Source bytes", min_value=0, value=200)
        dst_bytes = st.number_input("Destination bytes", min_value=0, value=1000)
        count = st.number_input("Connection count (same host, last 2s)", min_value=0, value=5)
    with col3:
        serror_rate = st.slider("SYN error rate", 0.0, 1.0, 0.0)
        same_srv_rate = st.slider("Same service rate", 0.0, 1.0, 1.0)
        logged_in = st.selectbox("Logged in?", [1, 0])

    if st.button("🔍 Score this connection", type="primary"):
        row = {c: 0 for c in COLUMN_NAMES}
        row.update({
            "protocol_type": protocol_type, "service": service, "flag": flag,
            "src_bytes": src_bytes, "dst_bytes": dst_bytes, "count": count,
            "srv_count": count, "serror_rate": serror_rate, "srv_serror_rate": serror_rate,
            "same_srv_rate": same_srv_rate, "logged_in": logged_in,
            "dst_host_count": 255, "dst_host_srv_count": 255,
            "dst_host_same_srv_rate": same_srv_rate,
        })
        single_df = pd.DataFrame([row])
        iso_scores, ae_scores = score_dataframe(single_df, preprocessor, iso_forest, autoencoder)

        iso_flag = iso_scores[0] >= thresholds["iso_threshold"]
        ae_flag = ae_scores[0] >= thresholds["ae_threshold"]

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Isolation Forest", "🚨 Attack" if iso_flag else "✅ Normal", f"score: {iso_scores[0]:.3f}")
        with c2:
            st.metric("Autoencoder", "🚨 Attack" if ae_flag else "✅ Normal", f"score: {ae_scores[0]:.3f}")

st.divider()
st.caption(
    "Both models trained only on normal NSL-KDD traffic (unsupervised anomaly detection). "
    "See `notebook.ipynb` for the full training pipeline and evaluation."
)
