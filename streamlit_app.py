import io
import json
import zipfile
from itertools import combinations
from pathlib import Path
from urllib.request import Request, urlopen

import altair as alt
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

    # Full co-occurrence graph G and polypharmacy complexity from Cells 3, 5, and 7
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

    # Induced clinical subgraph H (matches X[:, 0] exactly: 883/883, rho = 1.0000)
    H = G.subgraph(node_names)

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

        rows.append(
            {
                "Drug": name,
                "Bridge Score": float(bridge_score[idx]),
                "Degree (H)": int(round(deg[idx])),
                "Triangles (H)": int(round(tri[idx])),
                "Full Graph Degree": int(G.degree(name)) if G.has_node(name) else 0,
                "Reports": int(drug_report_count.get(name, 0)),
                "Avg Report Size": round(float(comp), 2) if not np.isnan(comp) else None,
                "Polypharmacy Group": group,
            }
        )

        if H.has_node(name):
            nbrs = sorted(
                H.neighbors(name),
                key=lambda n: H[name][n]["weight"],
                reverse=True,
            )[:15]
            neighbors_map[name] = [
                {
                    "Co-Reported Drug": n,
                    "Shared Reports": int(H[name][n]["weight"]),
                    "Neighbor Degree (H)": int(H.degree(n)),
                }
                for n in nbrs
            ]
        else:
            neighbors_map[name] = []

    metrics_df = (
        pd.DataFrame(rows)
        .sort_values(
            by=["Bridge Score", "Degree (H)", "Drug"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )
    metrics_df.insert(0, "Rank", metrics_df.index + 1)

    return {
        "metrics_df": metrics_df,
        "neighbors_map": neighbors_map,
        "full_nodes": int(G.number_of_nodes()),
        "full_edges": int(G.number_of_edges()),
        "full_components": int(nx.number_connected_components(G)),
        "sub_nodes": int(H.number_of_nodes()),
        "sub_edges": int(H.number_of_edges()),
        "sub_components": int(nx.number_connected_components(H)),
        "median_comp": median_comp,
        "source_info": (
            f"{csv_member.filename} ({csv_member.file_size:,} bytes, {len(df):,} rows) | "
            f"{feat_member.filename} {tuple(X.shape)} | {names_info}"
        ),
    }


st.title("FAERS Bridge Drug Explorer")
st.caption(
    "Interactive explorer matching the Regeneron STS notebook pipeline "
    "(Bridge Score = degree / (triangles + 1) on the 883-drug clinical subgraph H). "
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

st.caption(
    f"Loaded: {data['source_info']} | "
    f"Full raw graph G: {data['full_nodes']:,} nodes, {data['full_edges']:,} edges, "
    f"{data['full_components']} components"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Clinical Subgraph Nodes (H)", f"{data['sub_nodes']:,}")
c2.metric("Subgraph Edges (H)", f"{data['sub_edges']:,}")
c3.metric("Connected Components (H)", f"{data['sub_components']}")
c4.metric("Median Avg Report Size", f"{data['median_comp']:.2f} drugs")

st.divider()

scope = st.radio(
    "Scope",
    options=[
        "All (883 drugs)",
        "Complex (> median, High Polypharmacy)",
        "Simple (≤ median, Low Polypharmacy)",
    ],
    horizontal=True,
)
if scope.startswith("Complex"):
    scope_df = metrics_df[metrics_df["Polypharmacy Group"] == "Complex"].copy()
elif scope.startswith("Simple"):
    scope_df = metrics_df[metrics_df["Polypharmacy Group"] == "Simple"].copy()
else:
    scope_df = metrics_df.copy()

drug_list = scope_df["Drug"].tolist()
selected = st.selectbox("Search or select a drug", options=drug_list, index=0)
row = metrics_df.loc[metrics_df["Drug"] == selected].iloc[0]

st.subheader(selected)
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Overall Bridge Rank", f"#{int(row['Rank'])} / {n_ranked:,}")
m2.metric("Bridge Score", f"{row['Bridge Score']:.4f}")
m3.metric("Degree (H)", f"{int(row['Degree (H)'])}")
m4.metric("Triangles (H)", f"{int(row['Triangles (H)'])}")
avg_sz = f"{row['Avg Report Size']:.2f}" if pd.notna(row["Avg Report Size"]) else "N/A"
m5.metric("Polypharmacy Group", f"{row['Polypharmacy Group']} ({avg_sz})")

left, right = st.columns([1, 1.35])
with left:
    st.markdown("**Top Co-Reported Drugs (Subgraph H)**")
    nbr_df = pd.DataFrame(neighbors_map.get(selected, []))
    if not nbr_df.empty:
        st.dataframe(nbr_df, hide_index=True, width="stretch")
    else:
        st.write("No co-reported clinical-cohort neighbors found.")

with right:
    top_label = scope.split(" (")[0]
    st.markdown(f"**Top 15 Bridge Drugs — {top_label}**")
    top15 = scope_df.head(15).copy()
    chart = (
        alt.Chart(top15)
        .mark_bar()
        .encode(
            x=alt.X("Bridge Score:Q", title="Bridge Score (degree / (triangles + 1))"),
            y=alt.Y(
                "Drug:N",
                sort=top15["Drug"].tolist(),
                title=None,
                axis=alt.Axis(labelLimit=320),
            ),
            tooltip=[
                "Rank:Q",
                "Drug:N",
                alt.Tooltip("Bridge Score:Q", format=".4f"),
                "Degree (H):Q",
                "Triangles (H):Q",
                alt.Tooltip("Avg Report Size:Q", format=".2f"),
                "Polypharmacy Group:N",
            ],
        )
        .properties(height=450)
    )
    st.altair_chart(chart, width="stretch")

st.subheader("Full Cohort Rankings")
search = st.text_input(
    "Filter drugs by name (across selected scope)",
    placeholder="e.g., PEPCID, WELLBUTRIN, CALCIUM, OSELTAMIVIR",
)

filtered = scope_df
if search.strip():
    filtered = filtered[
        filtered["Drug"].str.contains(search.strip().upper(), na=False, regex=False)
    ]

display_cols = [
    "Rank",
    "Drug",
    "Bridge Score",
    "Degree (H)",
    "Triangles (H)",
    "Full Graph Degree",
    "Reports",
    "Avg Report Size",
    "Polypharmacy Group",
]
st.dataframe(
    filtered[display_cols],
    hide_index=True,
    width="stretch",
    column_config={
        "Bridge Score": st.column_config.NumberColumn(format="%.4f"),
        "Avg Report Size": st.column_config.NumberColumn(format="%.2f"),
    },
)

st.caption(
    "Note: Raw FAERS drug names are not yet collapsed across brand/generic or salt forms "
    "(e.g., ELIGARD / LEUPROLIDE ACETATE, OSELTAMIVIR / OSELTAMIVIR PHOSPHATE). "
    "Source code and methodology: https://github.com/avinashb854/fda-sts-project"
)
