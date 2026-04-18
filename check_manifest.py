import pandas as pd
manifest_path = 'artifacts/afm_ensemble/manifest.csv'
df = pd.read_csv(manifest_path, keep_default_na=False)
total = len(df)
missing_phase = (df['phase_path'] == '').sum()
print(f"Total samples: {total}")
print(f"Missing Phase: {missing_phase}")
print(f"Available Phase: {total - missing_phase}")
