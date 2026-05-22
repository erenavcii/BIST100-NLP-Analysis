import requests
import csv
import time

# Hocaya sunulacak 11 videoluk veri seti için YouTube linkleri
urls = [
    "https://www.youtube.com/watch?v=CuwK4mkwCXg",
    "https://www.youtube.com/watch?v=-069Czg_qTg",
    "https://www.youtube.com/watch?v=xpnAZd_WBcY",
    "https://www.youtube.com/watch?v=gX_T7QuvoKk",
    "https://www.youtube.com/watch?v=EcDcVxt2Tb8",
    "https://www.youtube.com/watch?v=R4K4Y9GNiWY",
    "https://www.youtube.com/watch?v=6vDFqYmF_aQ",
    "https://www.youtube.com/watch?v=3w2d806nrcI",
    "https://www.youtube.com/watch?v=C0vEPzsnweo",
    "https://www.youtube.com/watch?v=bUnGn9HuL3M",
    "https://www.youtube.com/watch?v=xMJyAwj5BJg"
]

results = []
API_URL = "http://127.0.0.1:8000/api/analyze"

print("="*60)
print("BIST100 VERİ SETİ OLUŞTURUCU BAŞLATILDI")
print("="*60)
print("Not: Bu işlem, NLP çıkarımı ve Gemini API çağrıları yaptığı için")
print("her video başına yaklaşık 10-15 saniye sürebilir.\n")

for i, url in enumerate(urls):
    print(f"[{i+1}/{len(urls)}] Analiz ediliyor: {url}")
    try:
        # Arka planda çalışan FastAPI'ye istek atıyoruz
        response = requests.post(API_URL, json={"url": url}, timeout=60)
        
        if response.status_code == 200:
            data = response.json()
            
            # NLP İstatistiklerini Al
            word_count = data.get("nlp_stats", {}).get("word_count", 0)
            processed_count = data.get("nlp_stats", {}).get("processed_word_count", 0)
            
            # Duygu Analizini Al (Yapay Zeka)
            sentiment_label = data.get("sentiment", {}).get("label", "Bilinmiyor")
            sentiment_score = data.get("sentiment", {}).get("score", 0)
            sentiment_exp = data.get("sentiment", {}).get("explanation", "")
            
            # Önemli Terimleri Al (NER - İlk 5 tanesi)
            entities = data.get("entities", [])
            top_entities = ", ".join([f"{e['entity']} ({e['count']})" for e in entities[:5]])
            
            results.append({
                "Video URL": url,
                "Durum": "Başarılı",
                "Toplam Kelime": word_count,
                "İşlenen NLP Kelimesi": processed_count,
                "Duygu Yönü": sentiment_label,
                "Güven Skoru / 10": sentiment_score,
                "Yapay Zeka Açıklaması": sentiment_exp.replace("\n", " "),
                "Tespit Edilen Varlıklar (Frekans)": top_entities
            })
            print(f"  -> Başarılı: {sentiment_label} (Skor: {sentiment_score}) | Kelimeler: {processed_count}")
        else:
            print(f"  -> API Hatası (HTTP {response.status_code})")
            results.append({
                "Video URL": url, "Durum": f"Hata {response.status_code}",
                "Toplam Kelime": 0, "İşlenen NLP Kelimesi": 0,
                "Duygu Yönü": "N/A", "Güven Skoru / 10": 0,
                "Yapay Zeka Açıklaması": "N/A", "Tespit Edilen Varlıklar (Frekans)": "-"
            })
    except Exception as e:
        print(f"  -> Bağlantı Hatası: {str(e)[:50]}...")
        results.append({
            "Video URL": url, "Durum": "Bağlantı Hatası",
            "Toplam Kelime": 0, "İşlenen NLP Kelimesi": 0,
            "Duygu Yönü": "N/A", "Güven Skoru / 10": 0,
            "Yapay Zeka Açıklaması": "N/A", "Tespit Edilen Varlıklar (Frekans)": "-"
        })
    
    # 5 saniye dinlenelim ki Gemini kotası dolmasın (429 Hatası)
    time.sleep(5)

# Tüm verileri Excel formatında (CSV) kaydet
csv_file = "hocanin_istedigi_veri_seti.csv"
print(f"\nİşlem tamam! Sonuçlar '{csv_file}' dosyasına yazılıyor...")

with open(csv_file, mode="w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=[
        "Video URL", "Durum", "Toplam Kelime", "İşlenen NLP Kelimesi", 
        "Duygu Yönü", "Güven Skoru / 10", "Yapay Zeka Açıklaması", "Tespit Edilen Varlıklar (Frekans)"
    ])
    writer.writeheader()
    for row in results:
        writer.writerow(row)

print("="*60)
print(f"MÜKEMMEL! Veri seti '{csv_file}' adıyla kaydedildi.")
print("Bu dosyayı Excel'de açıp hocanıza gönderebilirsiniz.")
print("="*60)
