import io
import json
import zipfile
from itertools import combinations
from pathlib import Path
from urllib.request import Request, urlopen

import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

try:
    import torch
except ImportError:
    st.set_page_config(page_title="FAERS Bridge Drug Explorer", layout="wide")
    st.error(
        "PyTorch (`torch`) is missing from this app's environment. "
        "Add `torch>=2.0` to your `app/requirements.txt` (or deploy from the root "
        "`requirements.txt`), commit, and reboot the app."
    )
    st.stop()

RELEASE_ZIP_URL = (
    "https://github.com/avinashb854/fda-sts-project/releases/download/"
    "v1.0/v1.0_Data_Artifacts.zip"
)

st.set_page_config(
    page_title="FAERS Bridge Drug Explorer",
    layout="wide",
)


def pick_zip_member(zf: zipfile.ZipFile, filename: str) -> zipfile.ZipInfo | None:
    target = filename.lower()
    matches = [
        info
        for info in zf.infolist()
        if not info.is_dir()
        and "__MACOSX" not in info.filename
        and Path(info.filename).name.lower() == target
    ]
    if not matches:
        return None
    return max(matches, key=lambda info: info.file_size)


@st.cache_data(show_spinner="Downloading v1.0_Data_Artifacts.zip from GitHub Release...")
def load_pipeline_data() -> dict:
    req = Request(RELEASE_ZIP_URL, headers={"User-Agent": "streamlit-app"})
    with urlopen(req, timeout=60) as resp:
        zip_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_member = pick_zip_member(zf, "clean_interactions.csv")
        feat_member = pick_zip_member(zf, "clinical_features_v2.pt")
        names_member = pick_zip_member(zf, "clinical_drug_names.json")

        if csv_member is None:
            raise FileNotFoundError("clean_interactions.csv not found in v1.0_Data_Artifacts.zip.")
        if feat_member is None:
            raise FileNotFoundError("clinical_features_v2.pt not found in v1.0_Data_Artifacts.zip.")

        with zf.open(csv_member) as fh:
            df = pd.read_csv(fh)
        with zf.open(feat_member) as fh:
            x_bytes = fh.read()
        X = torch.load(io.BytesIO(x_bytes), map_location="cpu", weights_only=True).numpy()

        names_info = "fallback (sorted G nodes)"
        raw_names = None
        if names_member is not None:
            with zf.open(names_member) as fh:
                raw_names = json.loads(fh.read().decode("utf-8"))
            names_info = f"{len(raw_names):,} names"

    if "drugs" not in df.columns:
        raise ValueError(
            f"Expected 'drugs' column in clean_interactions.csv, found: {list(df.columns)}"
        )

    # Exact co-occurrence graph and polypharmacy complexity from Cells 3, 5, and 7
    G = nx.Graph()
    drug_complexity_sum: dict[str, int] = {}
    drug_report_count: dict[str, int] = {}

    for raw in df["drugs"].dropna().astype(str):
        drugs = sorted({d.strip().upper() for d in raw.split("|") if d.strip()})
        report_size = len(drugs)
        for drug in drugs:
            drug_complexity_sum[drug] = drug_complexity_sum.get(drug, 0) + report_size
            drug_report_count[drug] = drug_report_count.get(drug, 0) + 1
        for drug_a, drug_b in combinations(drugs, 2):
            if G.has_edge(drug_a, drug_b):
                G[drug_a][drug_b]["weight"] += 1
            else:
                G.add_edge(drug_a, drug_b, weight=1)

    node_names = raw_names if raw_names is not None else sorted(d for d in G.nodes() if d)
    if len(node_names) != len(X):
        raise RuntimeError(
            f"Drug-name/order mismatch: {len(node_names)} names for {len(X)} feature rows."
        )

    # Exact Bridge Score formula from Cell 3
    deg = X[:, 0].astype(float)
    tri = np.clip(X[:, 3].astype(float), 0, None)
    bridge_score = deg / (tri + 1.0)

    # Exact polypharmacy complexity split from Cells 5 and 7
    avg_complexity = np.array(
        [
            (drug_complexity_sum[n] / drug_report_count[n])
            if n in drug_complexity_sum and drug_report_count[n] > 0
            else np.nan
            for n in node_names
        ],
        dtype=float,
    )
    median_comp = float(np.nanmedian(avg_complexity))

    rows = []
    neighbors_map: dict[str, list[dict]] = {}
    for idx, name in enumerate(node_names):
        comp = avg_complexity[idx]
        if np.isnan(comp):
            group = "Unknown"
        elif comp <= median_comp:
            group = "Simple"
        else:
            group = "Complex"

        raw_deg = int(G.degree(name)) if G.has_node(name) else 0
        rows.append(
            {
                "Drug": name,
                "Bridge Score": round(float(bridge_score[idx]), 4),
                "Degree (X[:, 0])": round(float(deg[idx]), 4),
                "Triangles (X[:, 3])": round(float(tri[idx]), 4),
                "Raw Graph Degree": raw_deg,
                "Reports": int(drug_report_count.get(name, 0)),
                "Avg Report Size": round(float(comp), 2) if not np.isnan(comp) else None,
                "Polypharmacy Group": group,
            }
        )

        if G.has_node(name):
            nbrs = sorted(
                G.neighbors(name),
                key=lambda n: G[name][n]["weight"],
                reverse=True,
            )[:15]
            neighbors_map[name] = [
                {
                    "Co-Reported Drug": n,
                    "Shared Reports": int(G[name][n]["weight"]),
                    "Neighbor Degree": int(G.degree(n)),
                }
                for n in nbrs
            ]
        else:
            neighbors_map[name] = []

    metrics_df = (
        pd.DataFrame(rows)
        .sort_values("Bridge Score", ascending=False)
        .reset_index(drop=True)
    )
    metrics_df.insert(0, "Rank", metrics_df.index + 1)

    return {
        "metrics_df": metrics_df,
        "neighbors_map": neighbors_map,
        "graph_nodes": int(G.number_of_nodes()),
        "graph_edges": int(G.number_of_edges()),
        "median_comp": median_comp,
        "source_info": (
            f"{csv_member.filename} ({csv_member.file_size:,} bytes, {len(df):,} rows) | "
            f"{feat_member.filename} {tuple(X.shape)} | {names_info}"
        ),
    }


st.title("FAERS Bridge Drug Explorer")
st.caption(
    "Interactive explorer matching the Regeneron STS notebook pipeline "
    "(Bridge Score = X[:, 0] / (clip(X[:, 3], 0) + 1)). "
    "Research use only; observational FAERS reports do not establish causation."
)

try:
    data = load_pipeline_data()
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

metrics_df = data["metrics_df"]
neighbors_map = data["neighbors_map"]
n_ranked = len(metrics_df)

st.caption(f"Loaded: {data['source_info']}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Ranked Drugs", f"{n_ranked:,}")
c2.metric("Full Graph Nodes", f"{data['graph_nodes']:,}")
c3.metric("Co-Occurrence Edges", f"{data['graph_edges']:,}")
c4.metric("Median Avg Report Size", f"{data['median_comp']:.2f} drugs")

st.divider()

drug_list = metrics_df["Drug"].tolist()
selected = st.selectbox("Search or select a drug", options=drug_list, index=0)
row = metrics_df.loc[metrics_df["Drug"] == selected].iloc[0]

st.subheader(selected)
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Bridge Rank", f"#{int(row['Rank'])} / {n_ranked:,}")
m2.metric("Bridge Score", f"{row['Bridge Score']:.4f}")
m3.metric("Degree (X[:, 0])", f"{row['Degree (X[:, 0])']:.4f}")
m4.metric("Triangles (clip X[:, 3])", f"{row['Triangles (X[:, 3])']:.4f}")
avg_sz = f"{row['Avg Report Size']:.2f}" if pd.notna(row["Avg Report Size"]) else "N/A"
m5.metric("Polypharmacy Group", f"{row['Polypharmacy Group']} ({avg_sz})")

left, right = st.columns(2)
with left:
    st.markdown("**Top Co-Reported Drugs (Full Graph)**")
    nbr_df = pd.DataFrame(neighbors_map.get(selected, []))
    if not nbr_df.empty:
        st.dataframe(nbr_df, hide_index=True, width="stretch")
    else:
        st.write("No co-reported neighbors found.")

with right:
    st.markdown("**Top 15 Bridge Drugs (`X[:, 0] / (clip(X[:, 3], 0) + 1)`)**")
    top15 = metrics_df.head(15)
    st.bar_chart(
        top15,
        x="Drug",
        y="Bridge Score",
        horizontal=True,
        sort="-Bridge Score",
        height=440,
        alt="Top 15 bridge drugs ranked by Bridge Score",
    )

st.subheader("Full Cohort Rankings")
f1, f2 = st.columns([3, 1])
with f1:
    search = st.text_input(
        "Filter drugs by name",
        placeholder="e.g., PEPCID, WELLBUTRIN, CALCIUM, TAMIFLU",
    )
with f2:
    group_filter = st.selectbox(
        "Polypharmacy group",
        options=["All", "Simple", "Complex"],
        index=0,
    )

filtered = metrics_df
if group_filter != "All":
    filtered = filtered[filtered["Polypharmacy Group"] == group_filter]
if search.strip():
    filtered = filtered[
        filtered["Drug"].str.contains(search.strip().upper(), na=False, regex=False)
    ]

st.dataframe(filtered, hide_index=True, width="stretch")

st.caption(
    "Source code and methodology: https://github.com/avinashb854/fda-sts-project"
)
