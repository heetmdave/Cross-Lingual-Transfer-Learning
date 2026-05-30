import pandas as pd
import numpy as np

base = "final_all_outputs"

def fmt(v):
    return f"{v*100:.2f}"

# Whisper + IndicVoices: Reverse Sequential
print("=== Whisper + IndicVoices: Reverse Sequential ===")
ms = pd.read_csv(f"{base}/whisper/indic/reverse_multistage_finetune.csv").sort_values("low_resource_rows")
for _, r in ms.iterrows():
    print(f"{int(r['high_resource_rows']):,} & {int(r['low_resource_rows']):,} & {fmt(r['wer'])} & {fmt(r['cer'])} \\\\")

# Whisper + IndicVoices: Reverse Single
print("\n=== Whisper + IndicVoices: Reverse Single ===")
si = pd.read_csv(f"{base}/whisper/indic/reverse_single_labg_baseline_bengali.csv")
if "experiment" in si.columns:
    si = si[~si["experiment"].str.contains("zero_shot", na=False)]
si = si.sort_values("rows")
for _, r in si.iterrows():
    print(f"{int(r['rows']):,} & {fmt(r['wer'])} & {fmt(r['cer'])} \\\\")

# Whisper + Shrutilipi: Reverse
print("\n=== Whisper + Shrutilipi: Reverse Sequential ===")
ms = pd.read_csv(f"{base}/whisper/shruti/reverse_multistage_finetune.csv").sort_values("low_resource_rows")
si = pd.read_csv(f"{base}/whisper/shruti/reverse_single_lang_baseline_bengali.csv")
if "experiment" in si.columns:
    si = si[~si["experiment"].str.contains("zero_shot", na=False)]
si = si.sort_values("rows")
si_dict = dict(zip(si["rows"].astype(int), zip(si["wer"], si["cer"])))
for _, r in ms.iterrows():
    lr = int(r["low_resource_rows"])
    hr = int(r["high_resource_rows"])
    sw, sc = si_dict.get(lr, (None, None))
    sw_s = fmt(sw) if sw else "—"
    sc_s = fmt(sc) if sc else "—"
    print(f"{hr:,} & {lr:,} & {fmt(r['wer'])} & {fmt(r['cer'])} & {sw_s} & {sc_s} \\\\")

# MMS + IndicVoices: Reverse
print("\n=== MMS + IndicVoices: Reverse ===")
ms = pd.read_csv(f"{base}/mms/indic/reverse_multistage_finetune.csv").sort_values("low_resource_rows")
si = pd.read_csv(f"{base}/mms/indic/reverse_single_lang_baseline_bengali.csv")
if "experiment" in si.columns:
    si = si[~si["experiment"].str.contains("zero_shot", na=False)]
si = si.sort_values("rows")
si_dict = dict(zip(si["rows"].astype(int), zip(si["wer"], si["cer"])))
for _, r in ms.iterrows():
    lr = int(r["low_resource_rows"])
    hr = int(r["high_resource_rows"])
    sw, sc = si_dict.get(lr, (None, None))
    sw_s = fmt(sw) if sw else "—"
    sc_s = fmt(sc) if sc else "—"
    print(f"{hr:,} & {lr:,} & {fmt(r['wer'])} & {fmt(r['cer'])} & {sw_s} & {sc_s} \\\\")

# MMS + Shrutilipi: Reverse
print("\n=== MMS + Shrutilipi: Reverse ===")
ms = pd.read_csv(f"{base}/mms/shruti/reverse_multistage_finetune.csv").sort_values("low_resource_rows")
si = pd.read_csv(f"{base}/mms/shruti/reverse_single_lang_baseline_bengali.csv")
if "experiment" in si.columns:
    si = si[~si["experiment"].str.contains("zero_shot", na=False)]
si = si.sort_values("rows")
si_dict = dict(zip(si["rows"].astype(int), zip(si["wer"], si["cer"])))
for _, r in ms.iterrows():
    lr = int(r["low_resource_rows"])
    hr = int(r["high_resource_rows"])
    sw, sc = si_dict.get(lr, (None, None))
    sw_s = fmt(sw) if sw else "—"
    sc_s = fmt(sc) if sc else "—"
    print(f"{hr:,} & {lr:,} & {fmt(r['wer'])} & {fmt(r['cer'])} & {sw_s} & {sc_s} \\\\")