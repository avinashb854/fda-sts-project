import io
import zipfile
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen

import networkx as nx
import pandas as pd
import streamlit as st

# Verify this URL matches your exact GitHub Release tag and zip filename
RELEASE_ZIP_URL = (
    "https://github.com/avinashb854/fda-sts-project/releases/download/"
    "v1.0/v1.0_Data_Artifacts.zip"
)

st.set_page_config(
    page_title="FAERS Bridge Drug Explorer",
    layout="wide",
)


def find_interactions_csv(root: Path) -> Path | None:
    direct = root / "clean_interactions.csv"
    if direct.exists():
        return direct
    matches = list(root.rglob("clean_interactions.csv"))
    return matches[0] if matches else None


def parse_drug_list(raw: str) -> list[str]:
    if "|" in raw:
        parts = raw.split("|")
    elif ";" in raw:
        parts = raw.split(";")
    else:
        parts = raw.split(",")
    return sorted({p.strip().upper() for p in parts if p.strip()})


@st.cache_data(show_spinner="Loading FAERS drug co-occurrence graph...")
def load_bridge_data(min_reports: int = 5):
    csv_path = find_interactions_csv(Path.cwd())

    if csv_path is None:
        cache_dir = Path("data_cache")
        cache_dir.mkdir(exist_ok=True)
        csv_path = find_interactions_csv(cache_dir)

    if csv_path is None:
        with urlopen(RELEASE_ZIP_URL, timeout=60) as resp:
            zip_bytes = resp.read()
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            zf.extractall(cache_dir)
        csv_path = find_interactions_csv(cache_dir)

    if csv_path is None:
        raise FileNotFoundError(
            "clean_interactions.csv not found locally or inside v1.0_Data_Artifacts.zip."
        )

    df = pd.read_csv(csv_path)
    if "drugs" not in df.columns:
        raise ValueError(
            f"Expected a 'drugs' column in clean_interactions.csv, found: {list(df.columns)}"
        )

    drug_counts: dict[str, int] = {}
    G = nx.Graph()

    for raw in df["drugs"].dropna().astype(str):
        drugs = parse_drug_list(raw)
        if len(drugs) < 2:
            continue
        for d in drugs:
            drug_counts[d] = drug_counts.get(d, 0) + 1
        for u, v in combinations(drugs, 2):
            if G.has_edge(u, v):
                G[u][v]["weight"] += 1
            else:
                G.add_edge(u, v, weight=1)

    keep = [d for d, c in drug_counts.items() if c >= min_reports and d in G]
    H = G.subgraph(keep).copy()

    triangles = nx.triangles(H)
    rows = []
    neighbors_map: dict[str, list[dict]] = {}

    for node in H.nodes():
        deg = H.degree(node)
        tri = triangles[node]
        score = deg / (tri + 1)
        rows.append(
            {
                "Drug": node,
                "Bridge Score": round(score, 4),
                "Degree": deg,
                "Triangles": tri,
                "Reports": drug_counts.get(node, 0),
            }
        )
        nbrs = sorted(
            H.neighbors(node),
            key=lambda n: H[node][n]["weight"],
            reverse=True,
        )[:15]
        neighbors_map[node] = [
            {
                "Co-Reported Drug": n,
                "Shared Reports": H[node][n]["weight"],
                "Neighbor Degree": H.degree(n),
            }
            for n in nbrs
        ]

    metrics_df = (
        pd.DataFrame(rows)
        .sort_values("Bridge Score", ascending=False)
        .reset_index(drop=True)
    )
    metrics_df.insert(0, "Rank", metrics_df.index + 1)
    return metrics_df, H.number_of_nodes(), H.number_of_edges(), neighbors_map


st.title("FAERS Bridge Drug Explorer")
st.caption(
    "Interactive explorer for the Regeneron STS pharmacovigilance network pipeline. "
    "Research use only; observational FAERS reports do not establish causation."
)

try:
    metrics_df, n_nodes, n_edges, neighbors_map = load_bridge_data(min_reports=5)
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.info(
        "Check that RELEASE_ZIP_URL matches your GitHub Release asset and that "
        "clean_interactions.csv has a 'drugs' column."
    )
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Mapped Drugs", f"{n_nodes:,}")
col2.metric("Co-Occurrence Edges", f"{n_edges:,}")
col3.metric("Top Bridge Score", f"{metrics_df['Bridge Score'].iloc[0]:.2f}")

st.divider()

drug_list = metrics_df["Drug"].tolist()
selected = st.selectbox("Search or select a drug", options=drug_list, index=0)
row = metrics_df.loc[metrics_df["Drug"] == selected].iloc[0]

st.subheader(selected)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Bridge Rank", f"#{int(row['Rank'])} / {n_nodes}")
m2.metric("Bridge Score", f"{row['Bridge Score']:.4f}")
m3.metric("Degree", int(row["Degree"]))
m4.metric("Local Triangles", int(row["Triangles"]))

left, right = st.columns(2)
with left:
    st.markdown("**Top Co-Reported Drugs**")
    nbr_df = pd.DataFrame(neighbors_map.get(selected, []))
    if not nbr_df.empty:
        st.dataframe(nbr_df, hide_index=True)
    else:
        st.write("No co-reported neighbors found.")

with right:
    st.markdown("**Top 15 Bridge Drugs (`degree / (triangles + 1)`)**")
    top15 = metrics_df.head(15)
    st.bar_chart(top15.set_index("Drug")["Bridge Score"])

st.subheader("Full Cohort Rankings")
search = st.text_input("Filter drugs by name", placeholder="e.g., PEPCID, WELLBUTRIN, VITAMIN D")
filtered = (
    metrics_df[metrics_df["Drug"].str.contains(search.strip().upper(), na=False)]
    if search.strip()
    else metrics_df
)
st.dataframe(filtered, hide_index=True)

st.caption(
    "Source code and methodology: https://github.com/avinashb854/fda-sts-project"
)
