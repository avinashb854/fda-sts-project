import ast
import io
import json
import zipfile
from itertools import combinations
from pathlib import Path
from urllib.request import Request, urlopen

import networkx as nx
import pandas as pd
import streamlit as st

RELEASE_ZIP_URL = (
    "https://github.com/avinashb854/fda-sts-project/releases/download/"
    "v1.0/v1.0_Data_Artifacts.zip"
)

st.set_page_config(
    page_title="FAERS Bridge Drug Explorer",
    layout="wide",
)


def parse_drug_list(raw: str) -> list[str]:
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return []

    # Handle JSON arrays or Python list/tuple/set strings like "['A', 'B']"
    if (s.startswith("[") and s.endswith("]")) or (
        s.startswith("(") and s.endswith(")")
    ):
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(s)
                if isinstance(parsed, (list, tuple, set)):
                    return sorted(
                        {str(p).strip().upper() for p in parsed if str(p).strip()}
                    )
            except Exception:
                pass
        s = s[1:-1]

    # Delimiter fallback (avoid splitting on / or \ because names like CALCIUM\VITAMIN D use \)
    if "|" in s:
        parts = s.split("|")
    elif ";" in s:
        parts = s.split(";")
    elif "\t" in s:
        parts = s.split("\t")
    else:
        parts = s.split(",")

    cleaned = [p.strip().strip("'\"").strip().upper() for p in parts]
    return sorted({c for c in cleaned if c})


@st.cache_data(show_spinner="Downloading v1.0_Data_Artifacts.zip from GitHub Release...")
def load_bridge_data(min_reports: int = 5) -> dict:
    # Always pull from the GitHub Release zip so local test/CI fixtures aren't picked up
    req = Request(RELEASE_ZIP_URL, headers={"User-Agent": "streamlit-app"})
    with urlopen(req, timeout=60) as resp:
        zip_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        matches = [
            info
            for info in zf.infolist()
            if not info.is_dir()
            and "__MACOSX" not in info.filename
            and Path(info.filename).name.lower() == "clean_interactions.csv"
        ]
        if not matches:
            zip_files = [info.filename for info in zf.infolist() if not info.is_dir()]
            return {
                "metrics_df": None,
                "error": (
                    "clean_interactions.csv not found inside v1.0_Data_Artifacts.zip. "
                    f"Files found: {zip_files}"
                ),
                "columns": [],
                "shape": (0, 0),
                "sample_df": pd.DataFrame(),
                "source_info": "not found",
            }

        # If multiple copies exist in the zip, pick the largest one
        best_member = max(matches, key=lambda info: info.file_size)
        with zf.open(best_member) as fh:
            df = pd.read_csv(fh)

    col_map = {c.strip().lower(): c for c in df.columns}
    meta = {
        "columns": list(df.columns),
        "shape": df.shape,
        "sample_df": df.head(5),
        "source_info": (
            f"{best_member.filename} "
            f"({best_member.file_size:,} bytes, {len(df):,} rows from GitHub Release)"
        ),
    }

    if "drugs" not in col_map:
        return {
            "metrics_df": None,
            "error": f"Expected a 'drugs' column, found: {list(df.columns)}",
            **meta,
        }

    drug_col = col_map["drugs"]
    parsed_series = df[drug_col].dropna().astype(str).map(parse_drug_list)
    non_empty = [lst for lst in parsed_series if lst]
    if not non_empty:
        return {
            "metrics_df": None,
            "error": "The 'drugs' column had no parseable drug values.",
            **meta,
        }

    multi_frac = sum(len(lst) >= 2 for lst in non_empty) / len(non_empty)
    id_candidates = [
        "safetyreportid",
        "report_id",
        "case_id",
        "caseid",
        "primaryid",
        "patient_id",
        "id",
    ]
    used_format = "multi_drug_per_row"

    if multi_frac < 0.05:
        id_col = next((col_map[k] for k in id_candidates if k in col_map), None)
        if id_col is not None:
            sub = df.dropna(subset=[id_col, drug_col]).copy()
            sub["_d"] = sub[drug_col].astype(str).map(parse_drug_list)
            grouped = sub.groupby(id_col)["_d"].agg(
                lambda seq: sorted({x for lst in seq for x in lst})
            )
            baskets = [b for b in grouped if len(b) >= 2]
            used_format = f"long_format_grouped_by_{id_col}"
        else:
            baskets = [lst for lst in non_empty if len(lst) >= 2]
    else:
        baskets = [lst for lst in non_empty if len(lst) >= 2]

    if not baskets:
        return {
            "metrics_df": None,
            "error": (
                "No multi-drug co-occurrences were found after parsing 'drugs'. "
                "Check the sample rows below for the exact delimiter or report ID column."
            ),
            **meta,
        }

    drug_counts: dict[str, int] = {}
    G = nx.Graph()

    for drugs in baskets:
        for d in drugs:
            drug_counts[d] = drug_counts.get(d, 0) + 1
        for u, v in combinations(drugs, 2):
            if G.has_edge(u, v):
                G[u][v]["weight"] += 1
            else:
                G.add_edge(u, v, weight=1)

    effective_min = min_reports
    keep = [d for d, c in drug_counts.items() if c >= effective_min and d in G]
    if not keep:
        effective_min = 1
        keep = list(G.nodes())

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

    if not rows:
        return {
            "metrics_df": None,
            "error": "Graph ended up empty after filtering.",
            **meta,
        }

    metrics_df = (
        pd.DataFrame(rows)
        .sort_values("Bridge Score", ascending=False)
        .reset_index(drop=True)
    )
    metrics_df.insert(0, "Rank", metrics_df.index + 1)

    return {
        "metrics_df": metrics_df,
        "n_nodes": H.number_of_nodes(),
        "n_edges": H.number_of_edges(),
        "neighbors_map": neighbors_map,
        "used_format": used_format,
        "effective_min": effective_min,
        "error": None,
        **meta,
    }


st.title("FAERS Bridge Drug Explorer")
st.caption(
    "Interactive explorer for the Regeneron STS pharmacovigilance network pipeline. "
    "Research use only; observational FAERS reports do not establish causation."
)

try:
    result = load_bridge_data(min_reports=5)
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

if result["metrics_df"] is None:
    st.error(result["error"])
    st.caption(f"Loaded: {result.get('source_info', 'unknown')}")
    st.write(f"**Shape:** {result['shape']} | **Columns:** {result['columns']}")
    if not result["sample_df"].empty:
        st.dataframe(result["sample_df"], hide_index=True)
    st.stop()

metrics_df = result["metrics_df"]
n_nodes = result["n_nodes"]
n_edges = result["n_edges"]
neighbors_map = result["neighbors_map"]

st.caption(f"Loaded: {result.get('source_info', 'unknown')}")

if result["effective_min"] < 5:
    st.warning(
        f"No drugs met min_reports=5, so the app fell back to "
        f"min_reports={result['effective_min']}."
    )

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
search = st.text_input(
    "Filter drugs by name", placeholder="e.g., PEPCID, WELLBUTRIN, VITAMIN D"
)
filtered = (
    metrics_df[metrics_df["Drug"].str.contains(search.strip().upper(), na=False)]
    if search.strip()
    else metrics_df
)
st.dataframe(filtered, hide_index=True)

st.caption(
    "Source code and methodology: https://github.com/avinashb854/fda-sts-project"
)
