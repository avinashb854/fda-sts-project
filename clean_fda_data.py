import json
import pandas as pd

print("Loading the massive raw_fda_data.json... (This might take a second)")

with open("raw_fda_data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print("Chewing through nested patient records to find polypharmacy cases...")
polypharmacy_cases = []

# The FDA stores actual patient reports inside a 'results' list
for report in data.get("results", []):
    try:
        # Dig into the nested JSON: report -> patient -> drug array
        drugs = report.get("patient", {}).get("drug", [])
        
        # Extract the actual chemical names (medicinalproduct)
        drug_names = [d.get("medicinalproduct") for d in drugs if d.get("medicinalproduct")]
        
        # We only want patients taking 2+ drugs for the interaction graph
        if len(drug_names) >= 2:
            # Combine them with a '|' pipe so our graph script can split them easily later
            polypharmacy_cases.append({"drugs": "|".join(drug_names)})
    except Exception:
        pass

# Convert our clean python list into a 2D matrix
df = pd.DataFrame(polypharmacy_cases)
df.to_csv("clean_interactions.csv", index=False)

print(f"Success! Filtered down to {len(df)} polypharmacy patients and saved as clean_interactions.csv.")