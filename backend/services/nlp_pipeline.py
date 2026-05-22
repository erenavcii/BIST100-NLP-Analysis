"""
NLP Pipeline Servisi
--------------------
Türkçe metin ön işleme pipeline'ı:
1. Normalization (küçük harf, noktalama temizleme)
2. Tokenization (kelime bazlı)
3. Türkçe Lemmatization (morfolojik kök bulma — suffix stripping)
4. Stop-word Removal (Türkçe stop-word çıkarma, finansal terimler korunarak)

NOT: Zeyrek kütüphanesi Python 3.13 ile uyumsuzluk yaşadığından,
Türkçe morfolojiye uygun özel bir suffix-stripping lemmatizer kullanılmıştır.
Bu yaklaşım, Türkçe'nin sondan eklemeli yapısını dikkate alır.
"""

import re
import json
from pathlib import Path

# ──────────────────────────────────────
# Veri dosyalarını yükle
# ──────────────────────────────────────
DATA_DIR = Path(__file__).parent.parent / "data"

# Gazetteer yükle
with open(DATA_DIR / "gazetteer.json", "r", encoding="utf-8") as f:
    GAZETTEER = json.load(f)

# Tüm gazetteer terimlerini tek bir set'te topla
ALL_GAZETTEER_TERMS = set()
for category, terms in GAZETTEER.items():
    for term in terms:
        ALL_GAZETTEER_TERMS.add(term.lower())

# Stop-word listesi yükle
with open(DATA_DIR / "stopwords_tr.txt", "r", encoding="utf-8") as f:
    STOP_WORDS = set(line.strip().lower() for line in f if line.strip())


# ──────────────────────────────────────
# Türkçe Suffix-Stripping Lemmatizer
# ──────────────────────────────────────

# Türkçe eklerin sıralı listesi (uzundan kısaya — greedy matching)
TURKISH_SUFFIXES = [
    # Çoğul + hal ekleri
    "lerinden", "larından", "lerine", "larına", "lerini", "larını",
    "lerde", "larda", "lerle", "larla", "lerin", "ların",
    "lere", "lara", "leri", "ları", "ler", "lar",
    # Hal ekleri — 3. kişi iyelik + hal birleşikleri "ini"'den ÖNCE gelmeli
    # (ekonomisini→ekonomi; "ini" önce olsaydı ekonomis kalırdı)
    "sini", "sını", "sünü", "sunu",
    "sine", "sına", "süne", "suna",
    "inden", "ından", "inde", "ında", "ine", "ına",
    "ini", "ını", "den", "dan", "de", "da", "ne", "na",
    "ni", "nı", "in", "ın", "un", "ün",
    # "e" ve "a" kaldırıldı — vokal-bitişli köklerde over-stripping yapıyordu
    # Vokal-bitişli datif: -ya / -ye (arabaya→araba, okumaya→okuma)
    "ya", "ye",
    # Fiil ekleri
    "iyor", "ıyor", "üyor", "uyor",
    "ecek", "acak", "miş", "mış", "müş", "muş",
    # Birleşik geçmiş zaman + 2. çoğul şahıs (-diniz/-tiniz)
    "diniz", "tiniz", "dınız", "tınız", "dünüz", "tünüz",
    "yor", "dı", "di", "du", "dü", "tı", "ti", "tu", "tü",
    # İyelik ekleri
    "imiz", "ımız", "ümüz", "umuz",
    "iniz", "ınız", "ünüz", "unuz",
    "si", "sı", "sü", "su",
    # Sıfat-fiil ve zarf-fiil
    "dığı", "diği", "duğu", "düğü",
    "arak", "erek",
    # Diğer
    "mek", "mak", "lik", "lık", "lük", "luk",
    "siz", "sız", "süz", "suz",
    "ci", "cı", "cu", "cü", "çi", "çı", "çu", "çü",
    "sel", "sal",
]

# Minimum kök uzunluğu — 3'e çıkarıldı: "ye", "ge" gibi 2-harfli yanlış kökler engellenir
MIN_STEM_LENGTH = 3


def turkish_lemmatize(word: str) -> str:
    """
    Türkçe suffix-stripping lemmatizer.
    
    Sondan eklemeli Türkçe yapısına göre ekleri sırasıyla kaldırır.
    Örnek: "hisselerinden" → "hisse", "yükseldiler" → "yüksel"
    """
    original = word
    word_lower = word.lower()
    
    # Gazetteer terimi ise dokunma
    if word_lower in ALL_GAZETTEER_TERMS or word in ALL_GAZETTEER_TERMS:
        return original
    
    # Sayılara dokunma
    if word.replace('.', '').replace(',', '').isdigit():
        return original
    
    # Ekleri kaldır (en uzundan en kısaya)
    for suffix in TURKISH_SUFFIXES:
        if word_lower.endswith(suffix) and len(word_lower) - len(suffix) >= MIN_STEM_LENGTH:
            return word_lower[:len(word_lower) - len(suffix)]
    
    return word_lower


def normalize_text(text: str) -> str:
    """
    Adım 1: Metin normalizasyonu.
    - URL'leri kaldır
    - Özel karakterleri temizle (Türkçe karakterler korunur)
    - Fazla boşlukları tek boşluğa indir
    """
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'[^\w\sçğıöşüÇĞİÖŞÜ/]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    """
    Adım 2: Kelime bazlı tokenization.
    """
    return text.split()


def lemmatize_tokens(tokens: list[str]) -> list[str]:
    """
    Adım 3: Türkçe lemmatization.
    Her kelimeyi morfolojik olarak analiz eder ve kökünü bulur.
    Gazetteer'deki terimler korunur.
    """
    return [turkish_lemmatize(token) for token in tokens]


def remove_stopwords(tokens: list[str]) -> tuple[list[str], int]:
    """
    Adım 4: Stop-word çıkarma.
    Gazetteer terimlerini ASLA çıkarmaz.
    """
    filtered = []
    removed_count = 0
    
    for token in tokens:
        token_lower = token.lower()
        
        # Gazetteer terimi ise KORU
        if token_lower in ALL_GAZETTEER_TERMS or token in ALL_GAZETTEER_TERMS:
            filtered.append(token)
            continue
        
        # Stop-word ise ÇIKAR
        if token_lower in STOP_WORDS:
            removed_count += 1
            continue
        
        # Tek karakterli kelimeler çıkar
        if len(token) <= 1 and not token.isdigit():
            removed_count += 1
            continue
        
        filtered.append(token)
    
    return filtered, removed_count


def process_text(text: str) -> dict:
    """
    Tam NLP pipeline'ını uygular.
    
    Returns:
        dict: NLP pipeline sonuçları
    """
    original_tokens = text.split()
    original_count = len(original_tokens)
    
    # 1. Normalization
    normalized = normalize_text(text)
    
    # 2. Tokenization
    tokens = tokenize(normalized)
    
    # 3. Lemmatization
    lemmatized = lemmatize_tokens(tokens)
    
    # 4. Stop-word Removal
    cleaned_tokens, removed_count = remove_stopwords(lemmatized)
    
    # Temizlenmiş metin
    cleaned_text = " ".join(cleaned_tokens)
    
    # Lemmatization örnekleri (kelime→kök dönüşümleri)
    samples = []
    for orig, lemma in zip(tokens, lemmatized):
        if orig.lower() != lemma.lower() and len(samples) < 15:
            samples.append(f"{orig} → {lemma}")
    
    return {
        "original_text": text,
        "cleaned_text": cleaned_text,
        "token_count_original": original_count,
        "token_count_cleaned": len(cleaned_tokens),
        "removed_stopwords_count": removed_count,
        "lemmatized_samples": samples
    }
