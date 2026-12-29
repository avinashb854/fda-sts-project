import json
from pathlib import Path
import networkx as nx
import numpy as np
import torch
import torch.nn as nn
from itertools import combinations
from collections import defaultdict

PROJECT_DIR = Path(__file__).resolve().parent

with (PROJECT_DIR / 'raw_fda_data.json').open('r', encoding='utf-8') as f:
    raw = json.load(f)

records = raw['results'] if isinstance(raw, dict) and 'results' in raw else raw

SEVERE_FLAGS = [
    'seriousnessdeath',
    'seriousnesslifethreatening',
    'seriousnesshospitalization',
    'seriousnessdisabling',
]

G = nx.Graph()
drug_total = defaultdict(int)
drug_severe = defaultdict(int)
drug_suspect = defaultdict(int)
drug_concomitant = defaultdict(int)
drug_interacting = defaultdict(int)
drug_coprescribed_sum = defaultdict(int)
drug_indications = defaultdict(set)
drug_routes = defaultdict(set)

for rec in records:
    is_severe = any(str(rec.get(flag)) == '1' for flag in SEVERE_FLAGS)
    drugs_raw = rec.get('patient', {}).get('drug', [])

    # Deduplicate drugs within a single report while keeping metadata
    seen_in_report = {}
    for d in drugs_raw:
        name = (d.get('medicinalproduct') or '').strip().upper()
        if not name:
            continue
        if name not in seen_in_report:
            seen_in_report[name] = d

    drugs = sorted(seen_in_report.keys())
    if not drugs:
        continue

    n_drugs = len(drugs)
    for name in drugs:
        entry = seen_in_report[name]
        drug_total[name] += 1
        if is_severe:
            drug_severe[name] += 1

        char = str(entry.get('drugcharacterization', ''))
        if char == '1':
            drug_suspect[name] += 1
        elif char == '2':
            drug_concomitant[name] += 1
        elif char == '3':
            drug_interacting[name] += 1

        drug_coprescribed_sum[name] += n_drugs
        ind = (entry.get('drugindication') or '').strip().upper()
        if ind:
            drug_indications[name].add(ind)
        rt = (entry.get('drugadministrationroute') or '').strip().upper()
        if rt:
            drug_routes[name].add(rt)

    if n_drugs >= 2:
        for u, v in combinations(drugs, 2):
            G.add_edge(u, v)

MIN_REPORTS = 5
valid_drugs = sorted([d for d in G.nodes() if drug_total[d] >= MIN_REPORTS])
G_sub = G.subgraph(valid_drugs).copy()

rates = np.array([drug_severe[d] / drug_total[d] for d in valid_drugs], dtype=np.float32)
threshold = np.percentile(rates, 80)
labels = (rates >= threshold).astype(np.float32)

# Topology features (0..4)
deg_dict = dict(G_sub.degree())
clustering_dict = nx.clustering(G_sub)
avg_nbr_deg_dict = nx.average_neighbor_degree(G_sub)
triangles_dict = nx.triangles(G_sub)
comp_size = {}
for comp in nx.connected_components(G_sub):
    sz = len(comp)
    for node in comp:
        comp_size[node] = sz

feature_names = [
    # Topology (5)
    'degree', 'clustering', 'avg_neighbor_deg', 'triangles', 'island_size',
    # Clinical / pharmacological profile (6, leak-free)
    'log_report_count', 'suspect_rate', 'concomitant_rate',
    'interacting_rate', 'avg_drugs_per_report', 'unique_indications'
]

features = np.array([
    [
        deg_dict[d],
        clustering_dict[d],
        avg_nbr_deg_dict[d],
        triangles_dict[d],
        comp_size[d],
        np.log1p(drug_total[d]),
        drug_suspect[d] / drug_total[d],
        drug_concomitant[d] / drug_total[d],
        drug_interacting[d] / drug_total[d],
        drug_coprescribed_sum[d] / drug_total[d],
        len(drug_indications[d]),
    ]
    for d in valid_drugs
], dtype=np.float32)

torch.save(torch.tensor(features), PROJECT_DIR / 'clinical_features_v2.pt')
torch.save(torch.tensor(labels), PROJECT_DIR / 'clinical_labels.pt')
with (PROJECT_DIR / 'clinical_drug_names.json').open('w', encoding='utf-8') as f:
    json.dump(valid_drugs, f, ensure_ascii=False)

def eval_logreg(X, y, name):
    rng = np.random.default_rng(42)
    p = rng.permutation(np.where(y == 1)[0])
    n = rng.permutation(np.where(y == 0)[0])
    sp, sn = int(0.8 * len(p)), int(0.8 * len(n))
    tr = np.concatenate([p[:sp], n[:sn]])
    te = np.concatenate([p[sp:], n[sn:]])
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Xtr = torch.tensor((X[tr] - mu) / sd)
    Xte = torch.tensor((X[te] - mu) / sd)
    ytr = torch.tensor(y[tr]).unsqueeze(1)
    yte = y[te]
    torch.manual_seed(42)
    m = nn.Linear(X.shape[1], 1)
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    pw = torch.tensor([(y[tr] == 0).sum() / (y[tr] == 1).sum()])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    for _ in range(300):
        opt.zero_grad()
        loss_fn(m(Xtr), ytr).backward()
        opt.step()
    s = m(Xte).detach().numpy().ravel()
    r = np.argsort(np.argsort(s)) + 1
    pos, neg = (yte == 1).sum(), (yte == 0).sum()
    auc = (r[yte == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)
    print(f"{name:28s}: {auc:.4f} AUC")

print(f"Drugs: {len(valid_drugs)} | High-Risk: {int(labels.sum())} ({100*labels.mean():.2f}%) | Threshold: {threshold:.3f}\n")
print("=== Honest 80/20 Ablation (PyTorch LogReg) ===")
eval_logreg(features[:, :5], labels, "Topology only (5 feats)")
eval_logreg(features[:, 5:], labels, "Clinical only (6 feats)")
eval_logreg(features, labels, "Topology + Clinical (11)")

print("\n=== Pearson Correlation with Clinical Severity ===")
for i, fname in enumerate(feature_names):
    corr = np.corrcoef(features[:, i], labels)[0, 1]
    print(f"{fname:22s}: {corr:+.4f}")