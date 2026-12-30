import json
import pandas as pd
import logging

# Configure basic logging to catch silent data loss
logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')

print("Loading the massive raw_fda_data.json... (This might take a second)")

with open("raw_fda_data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print("Chewing through nested patient records to find polypharmacy cases...")
polypharmacy_cases = []

for report in data.get("results", []):
    try:
        drugs = report.get("patient", {}).get("drug", [])
        
        # Extract, strip, uppercase, and deduplicate
        drug_names = set()
        for d in drugs:
            name = d.get("medicinalproduct")
            if name:
                drug_names.add(name.strip().upper())
        
        # Sort for structural consistency
        sorted_drugs = sorted(list(drug_names))
        
        if len(sorted_drugs) >= 2:
            polypharmacy_cases.append({"drugs": "|".join(sorted_drugs)})
            
    except Exception as e:
        logging.warning(f"Malformed record skipped: {e}")

df = pd.DataFrame(polypharmacy_cases)
df.to_csv("clean_interactions.csv", index=False)

print(f"Success! Filtered down to {len(df)} polypharmacy patients and saved as clean_interactions.csv.")