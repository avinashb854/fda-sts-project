import json
from pathlib import Path
import networkx as nx
import numpy as np
import torch
import torch.nn as nn
from itertools import combinations
from collections import defaultdict
from sklearn.model_selection import KFold

PROJECT_DIR = Path.cwd()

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
valid_drugs = np.array(sorted([d for d in G.nodes() if drug_total[d] >= MIN_REPORTS]))
rates = np.array([drug_severe[d] / drug_total[d] for d in valid_drugs], dtype=np.float32)

# Precompute non-leaking clinical features
clinical_features = np.array([
    [
        np.log1p(drug_total[d]),
        drug_suspect[d] / drug_total[d],
        drug_concomitant[d] / drug_total[d],
        drug_interacting[d] / drug_total[d],
        drug_coprescribed_sum[d] / drug_total[d],
        len(drug_indications[d]),
    ]
    for d in valid_drugs
], dtype=np.float32)

def extract_topology_features(graph, nodes):
    deg = dict(graph.degree())
    clust = nx.clustering(graph)
    avg_nbr = nx.average_neighbor_degree(graph)
    tri = nx.triangles(graph)
    comp_sz = {}
    for comp in nx.connected_components(graph):
        sz = len(comp)
        for node in comp:
            comp_sz[node] = sz
    
    feats = []
    for n in nodes:
        feats.append([
            deg.get(n, 0),
            clust.get(n, 0.0),
            avg_nbr.get(n, 0.0),
            tri.get(n, 0),
            comp_sz.get(n, 1)
        ])
    return np.array(feats, dtype=np.float32)

def evaluate_pipeline():
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    auc_scores_topology = []
    auc_scores_clinical = []
    auc_scores_combined = []

    for train_idx, test_idx in kf.split(valid_drugs):
        train_drugs = valid_drugs[train_idx]
        test_drugs = valid_drugs[test_idx]
        
        # Leak-Free Threshold Calculation (Training Only)
        train_rates = rates[train_idx]
        threshold = np.percentile(train_rates, 80)
        
        y_train = (train_rates >= threshold).astype(np.float32)
        y_test = (rates[test_idx] >= threshold).astype(np.float32)
        
        # Leak-Free Graph Topology (Training Graph Only)
        G_train = G.subgraph(train_drugs).copy()
        X_top_train = extract_topology_features(G_train, train_drugs)
        X_top_test = extract_topology_features(G_train, test_drugs) 

        X_clin_train = clinical_features[train_idx]
        X_clin_test = clinical_features[test_idx]
        
        X_train = np.hstack([X_top_train, X_clin_train])
        X_test = np.hstack([X_top_test, X_clin_test])
        
        # Normalize
        mu, sd = X_train.mean(0), X_train.std(0) + 1e-8
        X_train = (X_train - mu) / sd
        X_test = (X_test - mu) / sd

        # Helper for isolated training & evaluation
        def train_eval(X_tr, y_tr, X_te, y_te):
            X_tr_t = torch.tensor(X_tr)
            y_tr_t = torch.tensor(y_tr).unsqueeze(1)
            X_te_t = torch.tensor(X_te)
            
            m = nn.Linear(X_tr.shape[1], 1)
            opt = torch.optim.Adam(m.parameters(), lr=0.05)
            pw = torch.tensor([(y_tr == 0).sum() / max(1, (y_tr == 1).sum())])
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
            
            for _ in range(300):
                opt.zero_grad()
                loss_fn(m(X_tr_t), y_tr_t).backward()
                opt.step()
            
            preds = m(X_te_t).detach().numpy().ravel()
            r = np.argsort(np.argsort(preds)) + 1
            pos, neg = (y_te == 1).sum(), (y_te == 0).sum()
            if pos == 0 or neg == 0: return 0.5
            return (r[y_te == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)

        auc_scores_topology.append(train_eval(X_train[:, :5], y_train, X_test[:, :5], y_test))
        auc_scores_clinical.append(train_eval(X_train[:, 5:], y_train, X_test[:, 5:], y_test))
        auc_scores_combined.append(train_eval(X_train, y_train, X_test, y_test))

    print(f"Drugs: {len(valid_drugs)}")
    print("\n=== Honest 5-Fold Cross Validation ===")
    print(f"Topology only (5 feats) : {np.mean(auc_scores_topology):.4f} AUC")
    print(f"Clinical only (6 feats) : {np.mean(auc_scores_clinical):.4f} AUC")
    print(f"Topology + Clinical (11): {np.mean(auc_scores_combined):.4f} AUC")

evaluate_pipeline()

# Save final aligned artifacts natively
final_threshold = np.percentile(rates, 80)
final_labels = (rates >= final_threshold).astype(np.float32)
final_X_top = extract_topology_features(G.subgraph(valid_drugs), valid_drugs)
final_features = np.hstack([final_X_top, clinical_features])

torch.save(torch.tensor(final_features), PROJECT_DIR / 'clinical_features_v2.pt')
torch.save(torch.tensor(final_labels), PROJECT_DIR / 'clinical_labels.pt')
with (PROJECT_DIR / 'clinical_drug_names.json').open('w', encoding='utf-8') as f:
    json.dump(valid_drugs.tolist(), f, ensure_ascii=False)