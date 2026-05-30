import pandas as pd

# =============================================================
# EDIT THESE
# =============================================================
seq_csv = "final_all_outputs/mms/shruti/tamil_to_telugu.csv"
single_csv = "final_all_outputs/mms/shruti/single_lang_baseline_telugu.csv"
pair_name = "Ta→Te"

# Focused sweep configs (HR, LR) for Shrutilipi at 10% ratio
configs = [(1000, 100), (2000, 200), (5000, 500), (8000, 800), (10000, 1000)]
single_rows = [100, 200, 500, 800, 1000]

# =============================================================

# Sequential (same format as Whisper)
df_seq = pd.read_csv(seq_csv)
mask = pd.Series(False, index=df_seq.index)
for hr, lr in configs:
    mask |= (df_seq["high_resource_rows"] == hr) & (df_seq["low_resource_rows"] == lr)
df_seq = df_seq[mask]

# Single (different format: has experiment column, filter out zero_shot)
df_single = pd.read_csv(single_csv)
df_single = df_single[df_single["experiment"] == "single_lang_finetune"]
df_single = df_single[df_single["rows"].isin(single_rows)]

print(f"=== Sequential: matched {len(df_seq)}/{len(configs)} configs ===")
for _, r in df_seq.iterrows():
    print(f"  HR={int(r['high_resource_rows']):>6}, LR={int(r['low_resource_rows']):>5}  "
          f"WER={r['wer']*100:.2f}  CER={r['cer']*100:.2f}")

print(f"\n=== Single: matched {len(df_single)}/{len(single_rows)} rows ===")
for _, r in df_single.iterrows():
    print(f"  rows={int(r['rows']):>5}  WER={r['wer']*100:.2f}  CER={r['cer']*100:.2f}")

sw = round(df_seq['wer'].mean() * 100, 1)
sc = round(df_seq['cer'].mean() * 100, 1)
bw = round(df_single['wer'].mean() * 100, 1)
bc = round(df_single['cer'].mean() * 100, 1)
dw = round(bw - sw, 1)
dc = round(bc - sc, 1)

print(f"\n=== Averages ===")
print(f"Seq    WER: {sw}   CER: {sc}")
print(f"Single WER: {bw}   CER: {bc}")
print(f"Impr   WER: {dw}   CER: {dc}")

print(f"\n% Appendix table row")
print(f"{pair_name} & {sw} & {bw} & {sc} & {bc} \\\\")
print(f"\n% Main RQ1 table row")
print(f"{pair_name} & {dw} & {dc} \\\\")