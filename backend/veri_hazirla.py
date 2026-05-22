"""
Hibrit Egitim Verisi Hazirlama
================================
Kaynak 1: hocanin_istedigi_veri_seti.csv -> YouTube transkriptleri (yt-dlp)
Kaynak 2: HuggingFace Turkce duygu analizi verisi (dis kaynak)
Cikti   : backend/egitim_verisi.csv  (Metin | Etiket | Kaynak)
"""

import re
import sys
import json
import subprocess
import tempfile
import os
import pandas as pd
from pathlib import Path
from datasets import load_dataset

ROOT       = Path(__file__).parent.parent
BACKEND    = Path(__file__).parent
HOCA_CSV   = ROOT / "hocanin_istedigi_veri_seti.csv"
OUTPUT     = BACKEND / "egitim_verisi.csv"
YT_CACHE   = BACKEND / "youtube_cache.csv"   # YouTube verisi burada saklanir

print("=" * 60)
print("  HIBRIT EGITIM VERISI HAZIRLAMA")
print("=" * 60)


# ─────────────────────────────────────────────────────────────
# BOLUM 1: YouTube transkriptleri  (ic kaynak)
# ─────────────────────────────────────────────────────────────
print("\n[1/3] YouTube transkriptleri isleniyor...")

def extract_video_id(url: str) -> str:
    m = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


import sys as _sys
from pathlib import Path as _Path
_SCRIPTS = _Path(_sys.executable).parent
YTDLP_BIN = str(_SCRIPTS / "yt-dlp.exe") if (_SCRIPTS / "yt-dlp.exe").exists() else "yt-dlp"
COOKIES_FILE = BACKEND / "youtube_cookies.txt"

def fetch_transcript_ytdlp(vid_id: str) -> str | None:
    url = f"https://www.youtube.com/watch?v={vid_id}"
    with tempfile.TemporaryDirectory() as tmpdir:
        cmd = [
            YTDLP_BIN,
            "--write-auto-sub",
            "--sub-lang", "tr",
            "--sub-format", "json3",
            "--skip-download",
            "--js-runtimes", "node",
            "--remote-components", "ejs:github",
            "--no-warnings",
            "-o", os.path.join(tmpdir, "%(id)s"),
            url,
        ]
        if COOKIES_FILE.exists():
            cmd += ["--cookies", str(COOKIES_FILE)]
        result = subprocess.run(cmd, capture_output=True, text=True)

        sub_file = os.path.join(tmpdir, f"{vid_id}.tr.json3")
        if not os.path.exists(sub_file):
            # Bazi videolarda dil kodu farkli olabilir, herhangi json3 dosyasi bul
            candidates = [f for f in os.listdir(tmpdir) if f.endswith(".json3")]
            if not candidates:
                return None
            sub_file = os.path.join(tmpdir, candidates[0])

        with open(sub_file, encoding="utf-8") as f:
            data = json.load(f)

        texts = []
        for event in data.get("events", []):
            for seg in event.get("segs", []):
                t = seg.get("utf8", "").strip()
                if t and t != "\n":
                    texts.append(t)

        return " ".join(texts) if texts else None

# Etiketleri normalize et: Boga->Pozitif, Aya->Negatif, Notr->Notr
LABEL_NORMALIZE = {
    "Boga": "Pozitif", "Bo\u011fa": "Pozitif",
    "Aya":  "Negatif", "Ay\u0131":  "Negatif",
    "Notr": "Notr",    "N\u00f6tr": "Notr",
}

def normalize_label(lbl: str) -> str:
    return LABEL_NORMALIZE.get(lbl.strip(), lbl.strip())

# Cache varsa YouTube'u yeniden cekme
if YT_CACHE.exists():
    df_internal = pd.read_csv(YT_CACHE, encoding="utf-8-sig")
    print(f"  Cache bulundu: {len(df_internal)} cumle yuklendu ({YT_CACHE.name})")
else:
    print("  Cache yok, YouTube'dan cekiliyor...")
    hoca_df = pd.read_csv(HOCA_CSV, encoding="utf-8-sig")
    # "Durum" sutununu encoding-safe bul
    durum_col = [c for c in hoca_df.columns if "Durum" in c or "durum" in c.lower()][0]
    duygu_col = [c for c in hoca_df.columns if "Duygu" in c or "duygu" in c.lower()][0]
    basarili  = hoca_df[hoca_df[durum_col].str.contains("ar", na=False)].copy()

    internal_rows = []
    for _, row in basarili.iterrows():
        vid_id = extract_video_id(str(row["Video URL"]))
        label  = normalize_label(str(row[duygu_col]))
        if not vid_id or label == "N/A":
            continue
        try:
            full_text = fetch_transcript_ytdlp(vid_id)
            if not full_text:
                print(f"  ATLANDI {vid_id}: transkript bulunamadi")
                continue
            sentences = re.split(r"[.!?]+", full_text)
            sentences = [s.strip() for s in sentences if len(s.strip()) > 15]
            for sent in sentences:
                internal_rows.append({"Metin": sent, "Etiket": label, "Kaynak": "YOUTUBE"})
            print(f"  OK {vid_id}: {len(sentences)} cumle  [{label}]")
        except Exception as e:
            print(f"  HATA {vid_id}: {str(e)[:80]}")

    df_internal = pd.DataFrame(internal_rows)
    if len(df_internal) > 0:
        df_internal.to_csv(YT_CACHE, index=False, encoding="utf-8-sig")
        print(f"  Cache kaydedildi: {YT_CACHE.name}")
    else:
        print("  [UYARI] YouTube'dan veri cekilemedi (IP engellemesi olabilir).")
        print("  Birka\u00e7 saat sonra tekrar deneyin.")

print(f"\n  Toplam YouTube cumle: {len(df_internal)}")


# ─────────────────────────────────────────────────────────────
# BOLUM 2: HuggingFace dis kaynak
# turkish_product_reviews: 'sentence' + 'sentiment' (0=Negatif, 1=Pozitif)
# 235K Turkce urun yorumu — ikili sinif, dengeli ornekleme yapilacak
# ─────────────────────────────────────────────────────────────
print("\n[2/3] HuggingFace turkish_product_reviews indiriliyor...")

try:
    ds = load_dataset("turkish_product_reviews", split="train")
    df_hf = ds.to_pandas()

    print(f"  Sutunlar      : {list(df_hf.columns)}")
    print(f"  Toplam satir  : {len(df_hf)}")
    print(f"  Etiket dagilimi: {df_hf['sentiment'].value_counts().to_dict()}")

    # 0 -> Negatif, 1 -> Pozitif
    label_map = {0: "Negatif", 1: "Pozitif"}
    df_hf["Etiket"] = df_hf["sentiment"].map(label_map)
    df_hf = df_hf.rename(columns={"sentence": "Metin"})[["Metin", "Etiket"]].copy()
    df_hf["Kaynak"] = "HUGGINGFACE_TR_PRODUCT"

    # Her siniftan dengeli 700 satir
    SAMPLE_PER_CLASS = 700
    sampled = []
    for lbl in df_hf["Etiket"].unique():
        subset = df_hf[df_hf["Etiket"] == lbl]
        n = min(SAMPLE_PER_CLASS, len(subset))
        sampled.append(subset.sample(n=n, random_state=42))
    df_external = pd.concat(sampled, ignore_index=True)

    print(f"\n  Secilen HuggingFace satir (dengeli): {len(df_external)}")
    print(f"  Etiket dagilimi:\n{df_external['Etiket'].value_counts().to_string()}")

except Exception as e:
    print(f"  [KRITIK] HuggingFace verisi alinamadi: {e}")
    df_external = pd.DataFrame(columns=["Metin", "Etiket", "Kaynak"])


# ─────────────────────────────────────────────────────────────
# BÖLÜM 3: Birleştir ve kaydet
# ─────────────────────────────────────────────────────────────
print("\n[3/3] Veriler birlestiriliyor ve kaydediliyor...")

df_final = pd.concat([df_external, df_internal], ignore_index=True)
df_final = df_final.dropna(subset=["Metin", "Etiket"])
df_final = df_final[df_final["Metin"].str.strip() != ""]
df_final = df_final.sample(frac=1, random_state=42).reset_index(drop=True)
df_final.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print("\n" + "=" * 60)
print("  VERI SETI HAZIR!")
print("=" * 60)
print(f"  Dosya          : {OUTPUT}")
print(f"  Toplam satir   : {len(df_final)}")
print(f"  HuggingFace    : {len(df_external)} satir")
print(f"  YouTube        : {len(df_internal)} satir")
print(f"  Etiket dagilimi:\n{df_final['Etiket'].value_counts().to_string()}")
print("=" * 60)
