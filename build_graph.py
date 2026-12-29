import pandas as pd
import networkx as nx
from itertools import combinations

print("Loading the clean interactions dataset...")
df = pd.read_csv("clean_interactions.csv")

# Initialize the empty mathematical web
G = nx.Graph()

print("Building the multi-drug graph network... (This takes a few seconds)")

# Loop through every patient's drug list
for index, row in df.iterrows():
    # Split the clean text back into a real Python list
    drugs = [d.strip() for d in str(row['drugs']).split('|')]
    
    # Connect every drug in that patient's list to each other
    for drug_a, drug_b in combinations(drugs, 2):
        if G.has_edge(drug_a, drug_b):
            G[drug_a][drug_b]['weight'] += 1 # Strengthen the connection if we see it again
        else:
            G.add_edge(drug_a, drug_b, weight=1) # Create a new connection

print(f"Graph architecture complete! Constructed {G.number_of_nodes()} unique drugs (nodes) and {G.number_of_edges()} interactions (edges).")