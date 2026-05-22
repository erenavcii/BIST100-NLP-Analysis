"""
NER (Named Entity Recognition) Servisi
---------------------------------------
Hibrit NER sistemi:
1. Gazetteer tabanlı: Bilinen hisse kodları ve finansal terimlerle eşleştirme
2. Pattern tabanlı: Bilinmeyen potansiyel hisse kodlarını regex ile yakalama
3. Otomatik sözlük genişletme: Yeni terim adaylarını tespit etme
"""

import re
import json
from pathlib import Path
from collections import Counter

DATA_DIR = Path(__file__).parent.parent / "data"

# Gazetteer yükle
with open(DATA_DIR / "gazetteer.json", "r", encoding="utf-8") as f:
    GAZETTEER = json.load(f)


def find_entities(text: str) -> list[dict]:
    """
    Metinde finansal varlıkları (entity) bulur.
    
    Hibrit yaklaşım:
    1. Gazetteer'deki hisse kodlarını ara
    2. Gazetteer'deki teknik terimleri ara
    3. Bilinmeyen büyük harfli kelimeleri potansiyel hisse olarak işaretle
    
    Returns:
        list[dict]: [{entity: str, type: str, count: int}, ...]
    """
    entities = []
    entity_counter = Counter()
    
    # 1. Hisse kodlarını bul
    for code in GAZETTEER.get("hisse_kodlari", []):
        # Tam kelime eşleşmesi (word boundary)
        pattern = r'\b' + re.escape(code) + r'\b'
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            entity_counter[(code, "HISSE")] += len(matches)
    
    # 2. Endeksleri bul
    for index in GAZETTEER.get("endeksler", []):
        pattern = r'\b' + re.escape(index) + r'\b'
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            entity_counter[(index, "ENDEKS")] += len(matches)
    
    # 3. Teknik indikatörleri bul
    for indicator in GAZETTEER.get("teknik_indikatorler", []):
        pattern = r'\b' + re.escape(indicator) + r'\b'
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            entity_counter[(indicator, "İNDİKATÖR")] += len(matches)
    
    # 4. Teknik terimleri bul
    for term in GAZETTEER.get("teknik_terimler", []):
        pattern = r'\b' + re.escape(term) + r'\b'
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            entity_counter[(term, "TEKNİK_TERİM")] += len(matches)
    
    # 5. Finansal metrikleri bul
    for metric in GAZETTEER.get("finansal_metrikler", []):
        pattern = r'\b' + re.escape(metric) + r'\b'
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            entity_counter[(metric, "FİNANSAL_METRİK")] += len(matches)
    
    # 6. Genel finans terimlerini bul
    for term in GAZETTEER.get("genel_finans_terimleri", []):
        pattern = r'\b' + re.escape(term) + r'\b'
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            entity_counter[(term, "FİNANS_TERİMİ")] += len(matches)
    
    # Entity listesini oluştur ve frekansa göre sırala
    for (entity, etype), count in entity_counter.most_common():
        entities.append({
            "entity": entity,
            "type": etype,
            "count": count
        })
    
    return entities


def find_new_term_candidates(text: str) -> list[str]:
    """
    Gazetteer'de olmayan potansiyel yeni terimleri tespit eder.
    
    Kural: 3-5 büyük harfli kelimeler ve sık geçen bilinmeyen terimler.
    Bu adaylar kullanıcıya "sözlüğe eklemek ister misiniz?" diye sorulabilir.
    
    Returns:
        list[str]: Potansiyel yeni terim adayları
    """
    # Gazetteer'deki tüm terimleri küçük harfe çevir (karşılaştırma için)
    known_terms = set()
    for category, terms in GAZETTEER.items():
        for term in terms:
            known_terms.add(term.upper())
            known_terms.add(term.lower())
            known_terms.add(term)
    
    # 3-5 büyük harfli kelimeleri bul (potansiyel hisse kodu)
    potential_codes = re.findall(r'\b[A-ZÇĞİÖŞÜ]{3,5}\b', text)
    
    # Bilinen terimleri ve yaygın kısaltmaları filtrele
    common_words = {"BIR", "BEN", "SEN", "BIZ", "SIZ", "VAR", "YOK", "VE", "AMA", "BU", "DA", "DE"}
    
    candidates = Counter()
    for code in potential_codes:
        if code not in known_terms and code not in common_words:
            candidates[code] += 1
    
    # En az 2 kez geçen adayları döndür
    return [code for code, count in candidates.most_common(10) if count >= 2]
