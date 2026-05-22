"""
ROUGE Degerlendirme: TextRank vs Gemini AI
==========================================
Referans (gold standard): hocanin_istedigi_veri_seti.csv'deki
  'Yapay Zeka Aciklamasi' sutunu — onceden uretilmis Gemini ozetleri

TextRank ozetleri transkript metninden uretilip bu referansa
karsilastirilir; Gemini ozetleri de ayni referansa karsilastirilir.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from services.textrank import summarize, compute_rouge

BACKEND   = Path(__file__).parent
ROOT      = BACKEND.parent
TRANS_TXT = BACKEND / "Transkripts.txt"
HOCA_CSV  = ROOT / "hocanin_istedigi_veri_seti.csv"

print("=" * 70)
print("  ROUGE DEGERLENDIRME  --  TextRank vs Gemini AI")
print("=" * 70)


# ─────────────────────────────────────────────────────────
# 1. Gemini ozetlerini CSV'den yukle
# ─────────────────────────────────────────────────────────
import pandas as pd

df = pd.read_csv(HOCA_CSV, encoding="utf-8-sig")

# Gecerli satirlar: Durum=Basarili, ozet bos degil
durum_col  = [c for c in df.columns if "Durum"  in c][0]
ozet_col   = [c for c in df.columns if "Yapay"  in c][0]
duygu_col  = [c for c in df.columns if "Duygu"  in c][0]

valid = df[
    df[durum_col].str.contains("ar", na=False) &
    df[ozet_col].notna() &
    (~df[ozet_col].str.startswith("Duyarl", na=False)) &
    (~df[ozet_col].str.startswith("N/A", na=False))
].reset_index(drop=True)

gemini_summaries = valid[ozet_col].tolist()
print(f"\n[1/3] {len(gemini_summaries)} gecerli Gemini ozeti yuklendi.")


# ─────────────────────────────────────────────────────────
# 2. Transkriptleri yukle ve temizle
# ─────────────────────────────────────────────────────────
def clean_timestamps(text: str) -> str:
    text = re.sub(r"\d+:\d+\d+ dakika \d+ saniye", " ", text)
    text = re.sub(r"\d+:\d+\d+ saniye", " ", text)
    text = re.sub(r"^\s*\d{1,2}:\d{2}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


raw_text  = TRANS_TXT.read_text(encoding="utf-8-sig")
sections  = re.split(r"=== VIDEO \d+ ===", raw_text)
sections  = [clean_timestamps(s.strip()) for s in sections if s.strip()]

# Sadece gecerli Gemini ozetlerine karsilik gelen bolumler
count = min(len(sections), len(gemini_summaries))
print(f"[2/3] {len(sections)} transkript bolumu, {count} tanesi kullanilacak.\n")


# ─────────────────────────────────────────────────────────
# 3. ROUGE hesapla: TextRank ve Gemini --> referans olarak
#    tam transkriptin ilk 300 kelimesi (lead paragraph)
# ─────────────────────────────────────────────────────────
def lead_reference(text: str, n_words: int = 300) -> str:
    """Ilk N kelimeyi referans olarak kullan (lead paragraph)."""
    words = text.split()
    return " ".join(words[:n_words])


print("[3/3] ROUGE skorlari hesaplaniyor...\n")

results = []

for i in range(count):
    text    = sections[i]
    gem_oz  = gemini_summaries[i]
    tr_oz   = summarize(text, ratio=0.25, max_sentences=4)
    ref     = lead_reference(text, n_words=300)

    tr_scores  = compute_rouge(tr_oz,  ref)
    gem_scores = compute_rouge(gem_oz, ref)

    results.append({
        "video":    i + 1,
        "tr_r1":    tr_scores["rouge1"]["f1"],
        "tr_r2":    tr_scores["rouge2"]["f1"],
        "tr_rl":    tr_scores["rougeL"]["f1"],
        "gm_r1":    gem_scores["rouge1"]["f1"],
        "gm_r2":    gem_scores["rouge2"]["f1"],
        "gm_rl":    gem_scores["rougeL"]["f1"],
    })

    print(f"--- Video {i+1} ---")
    print(f"  Ref (ilk 300 kelime oncesi): {ref[:80]}...")
    print(f"  TextRank: {tr_oz[:80]}...")
    print(f"  Gemini  : {gem_oz[:80]}...")
    print(f"  {'Metrik':<10} {'TextRank':>10} {'Gemini AI':>10}")
    print(f"  {'-'*32}")
    print(f"  {'ROUGE-1':<10} {tr_scores['rouge1']['f1']:>10.4f} {gem_scores['rouge1']['f1']:>10.4f}")
    print(f"  {'ROUGE-2':<10} {tr_scores['rouge2']['f1']:>10.4f} {gem_scores['rouge2']['f1']:>10.4f}")
    print(f"  {'ROUGE-L':<10} {tr_scores['rougeL']['f1']:>10.4f} {gem_scores['rougeL']['f1']:>10.4f}")
    print()


# ─────────────────────────────────────────────────────────
# 4. Ozet tablo
# ─────────────────────────────────────────────────────────
def avg(lst):
    return sum(lst) / len(lst) if lst else 0.0

tr_r1_avg  = avg([r["tr_r1"]  for r in results])
tr_r2_avg  = avg([r["tr_r2"]  for r in results])
tr_rl_avg  = avg([r["tr_rl"]  for r in results])
gm_r1_avg  = avg([r["gm_r1"]  for r in results])
gm_r2_avg  = avg([r["gm_r2"]  for r in results])
gm_rl_avg  = avg([r["gm_rl"]  for r in results])

print("=" * 70)
print("  ORTALAMA ROUGE SKORLARI (10 video)")
print("=" * 70)
print(f"  {'Metrik':<10} {'TextRank':>12} {'Gemini AI':>12}  {'Kazanan':>10}")
print(f"  {'-'*48}")
print(f"  {'ROUGE-1':<10} {tr_r1_avg:>12.4f} {gm_r1_avg:>12.4f}  {'TextRank' if tr_r1_avg >= gm_r1_avg else 'Gemini':>10}")
print(f"  {'ROUGE-2':<10} {tr_r2_avg:>12.4f} {gm_r2_avg:>12.4f}  {'TextRank' if tr_r2_avg >= gm_r2_avg else 'Gemini':>10}")
print(f"  {'ROUGE-L':<10} {tr_rl_avg:>12.4f} {gm_rl_avg:>12.4f}  {'TextRank' if tr_rl_avg >= gm_rl_avg else 'Gemini':>10}")
print("=" * 70)
print()
print("Metodoloji notlari:")
print("  Referans  : Her videonun transkriptinden ilk 300 kelime (lead paragraph)")
print("  TextRank  : Extractive ozetleme — orijinal cumleleri seckiye alir")
print("  Gemini AI : Abstractive ozetleme — kendi kelimeleriyle uretir")
print("  Not       : Abstractive ozetler referansla dusuk n-gram ortusumu")
print("              gosterebilir; bu beklenen bir durumdur.")
