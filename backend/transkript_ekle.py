"""
Transkripts.txt -> egitim_verisi.csv ekleyici
=============================================
- Zaman damgalarini temizler
- Cumlelere boler
- Etiketleri hocanin_istedigi_veri_seti.csv'den alir
- Mevcut egitim_verisi.csv'ye ekler
"""

import re
import sys
import pandas as pd
from pathlib import Path

BACKEND   = Path(__file__).parent
ROOT      = BACKEND.parent
TRANS_TXT = BACKEND / "Transkripts.txt"
HOCA_CSV  = ROOT / "hocanin_istedigi_veri_seti.csv"
OUTPUT    = BACKEND / "egitim_verisi.csv"

print("=" * 60)
print("  TRANSKRIPT EKLEME ARACI")
print("=" * 60)

# ─────────────────────────────────────────────────────────
# 1. Etiketleri CSV'den al (N/A satiri atla)
# ─────────────────────────────────────────────────────────
hoca_df = pd.read_csv(HOCA_CSV, encoding="utf-8-sig")
duygu_col = [c for c in hoca_df.columns if "Duygu" in c or "duygu" in c.lower()][0]

LABEL_NORMALIZE = {
    "Boga": "Pozitif", "Bo\u011fa": "Pozitif",
    "Aya":  "Negatif", "Ay\u0131":  "Negatif",
    "Notr": "Notr",    "N\u00f6tr": "Notr",
}

valid_rows = hoca_df[hoca_df[duygu_col] != "N/A"].reset_index(drop=True)
labels_in_order = [LABEL_NORMALIZE.get(str(v).strip(), None) for v in valid_rows[duygu_col]]
labels_in_order = [l for l in labels_in_order if l]

print(f"\n[1/4] CSV'den {len(labels_in_order)} gecerli etiket alindi:")
for i, lbl in enumerate(labels_in_order, 1):
    print(f"  Bolum {i}: {lbl}")

# ─────────────────────────────────────────────────────────
# 2. Transkripts.txt oku ve bolum bolum ayir
# ─────────────────────────────────────────────────────────
print(f"\n[2/4] {TRANS_TXT.name} okunuyor...")
text = TRANS_TXT.read_text(encoding="utf-8-sig")

# Bolum basliklarinda bol
sections_raw = re.split(r"=== VIDEO \d+ ===", text)
sections_raw = [s.strip() for s in sections_raw if s.strip()]

print(f"  {len(sections_raw)} transkript bolumu bulundu")
if len(sections_raw) != len(labels_in_order):
    print(f"  [UYARI] Bolum sayisi ({len(sections_raw)}) ile etiket sayisi ({len(labels_in_order)}) eslesmiyor!")
    count = min(len(sections_raw), len(labels_in_order))
    print(f"  Ilk {count} bolum isleniyor.")
else:
    count = len(sections_raw)

# ─────────────────────────────────────────────────────────
# 3. Zaman damgalarini temizle ve cumlele
# ─────────────────────────────────────────────────────────
def clean_timestamps(text: str) -> str:
    # "0:077 saniye..." veya "1:061 dakika 6 saniye..." kalibini temizle
    text = re.sub(r"\d+:\d+\d+ dakika \d+ saniye", " ", text)
    text = re.sub(r"\d+:\d+\d+ saniye", " ", text)
    # Satir basindaki M:SS veya MM:SS kalibini temizle
    text = re.sub(r"^\s*\d{1,2}:\d{2}\s*", "", text, flags=re.MULTILINE)
    # Fazla bosluk ve satir sonlarini duzenle
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def split_sentences(text: str) -> list[str]:
    sents = re.split(r"[.!?]+", text)
    sents = [s.strip() for s in sents if len(s.strip()) > 20]
    return sents

print("\n[3/4] Zaman damgalari temizleniyor ve cumlele yapiliyor...")

new_rows = []
for i in range(count):
    raw   = sections_raw[i]
    label = labels_in_order[i]
    clean = clean_timestamps(raw)
    sents = split_sentences(clean)
    for sent in sents:
        new_rows.append({"Metin": sent, "Etiket": label, "Kaynak": "YOUTUBE_MANUAL"})
    print(f"  Bolum {i+1} ({label}): {len(sents)} cumle")

df_new = pd.DataFrame(new_rows)
print(f"\n  Toplam yeni cumle: {len(df_new)}")
print(f"  Etiket dagilimi:\n{df_new['Etiket'].value_counts().to_string()}")

# ─────────────────────────────────────────────────────────
# 4. Mevcut egitim_verisi.csv'ye ekle
# ─────────────────────────────────────────────────────────
print(f"\n[4/4] {OUTPUT.name}'ye ekleniyor...")

if OUTPUT.exists():
    df_existing = pd.read_csv(OUTPUT, encoding="utf-8-sig")
    print(f"  Mevcut satirlar: {len(df_existing)}")
    df_final = pd.concat([df_existing, df_new], ignore_index=True)
else:
    df_final = df_new

df_final = df_final.dropna(subset=["Metin", "Etiket"])
df_final = df_final[df_final["Metin"].str.strip() != ""]
df_final = df_final.sample(frac=1, random_state=42).reset_index(drop=True)
df_final.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print("\n" + "=" * 60)
print("  TAMAMLANDI!")
print("=" * 60)
print(f"  Toplam satir : {len(df_final)}")
print(f"  Etiket dagilimi:\n{df_final['Etiket'].value_counts().to_string()}")
print(f"  Kaynak dagilimi:\n{df_final['Kaynak'].value_counts().to_string()}")
print("=" * 60)
