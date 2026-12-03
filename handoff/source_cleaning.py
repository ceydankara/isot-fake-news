"""ISOT Fake News: kaynak işareti temizleme ve veri hazırlama.

Bu dosya ISOT_Fake_News_Full_Models.ipynb notebook'undaki (Bölüm 7) ön işleme
kodunun birebir kopyasıdır. Model geliştirme aşamasında yeni bir haberi tahmin etmeden önce
aynı temizliği uygulamak için bu dosyayı kullanmalıdır.

Kullanım:
    from source_cleaning import clean_source_cues
    clean_source_cues("WASHINGTON (Reuters) - The Senate voted on Tuesday.")
    # -> "The Senate voted on Tuesday."

    # İşlenmiş veriyi ham CSV'lerden yeniden üretmek için:
    from source_cleaning import build_model_dataset, make_split
    df, report = build_model_dataset("Fake.csv", "True.csv")
    df["split"] = make_split(df)
"""
import re

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.20

AGENCY_NAMES = [
    "Thomson Reuters", "Reuters", "Associated Press", "AP", "AFP", "Agence France-Presse",
    "Agence France Presse", "Bloomberg", "UPI", "United Press International", "Xinhua",
    "TASS", "Interfax", "Kyodo", "Yonhap", "EFE", "ANSA", "dpa", "PTI", "Anadolu",
]
AGENCY_PATTERN = "|".join(sorted((re.escape(a) for a in AGENCY_NAMES), key=len, reverse=True))

SOURCE_CLEANING_RULES = [
    ("1 Dateline imzası",
     re.compile(rf"^\s*(?:\([^)]{{0,300}}\)\s*)?[\w .,'’/&-]{{0,100}}?\(\s*(?:{AGENCY_PATTERN})\s*\)\s*[-–—]*\s*", re.I)),
    ("2 Parantez içi ajans",
     re.compile(rf"\(\s*(?:{AGENCY_PATTERN})\s*\)", re.I)),
    ("3 Twitter şablonu",
     re.compile(r"the following statements.{0,40}?were posted to the verified twitter accounts?.{0,250}?"
                r"reuters has not edited the statements or confirmed their accuracy\.?", re.I | re.S)),
    ("4 Künye (Reporting by...)",
     re.compile(r"\(?\b(?:Reporting|Additional reporting|Writing|Editing|Compiled) by\b[^)\n]{0,300}\)?\s*$")),
    ("5 Sponsor notu",
     re.compile(r"(?:This (?:article|story)[^.]{0,120}?funded in part by[^.]*\.\s*)?"
                r"It was independently created by the Reuters editorial staff\.[^.]*\.", re.I)),
    ("6 Görsel kaynağı (sonda)",
     re.compile(r"\b(?:featured|feature|header|top)\s+(?:image|photo|picture)s?\b\s*(?:via|by|credit|courtesy(?: of)?|from|:|-)?[^\n]{0,250}$"
                r"|\b(?:image|photo|picture)s?\s*(?:via|by|credit|courtesy of)\s*:?[^\n]{0,120}$", re.I)),
    ("7 Fotoğraf kredisi (/ Reuters)",
     re.compile(rf"\b(?:photos?|images?)\s*:\s*(?:[A-Z][\w.]*\s*){{0,4}}/\s*(?:{AGENCY_PATTERN})\b")),
    ("8 Kaynak etiketi (sonda)",
     re.compile(r"\b(?:via|source|read more)\s*:\s*[^\n]{0,80}$", re.I)),
    ("9 Site imzası",
     re.compile(r"^\s*21st Century Wire says\s*", re.I)),
]
WHITESPACE = re.compile(r"\s+")


def prepare_raw_text(text) -> str:
    """Ham metin: içerik korunur, yalnızca baş/son boşluklar kırpılır."""
    return str(text).strip()


def clean_source_cues(text: str, return_removed: bool = False):
    """Metinden ajans imzası ve kaynak künyelerini siler.

    return_removed=True ise silinen parçaları da (kural adı, parça) listesi olarak döndürür.
    """
    removed = []
    cleaned = str(text)
    for rule_name, regex in SOURCE_CLEANING_RULES:
        cleaned = cleaned.rstrip()          # sona sabitlenmiş kurallar için
        if return_removed:
            removed.extend((rule_name, m.group(0).strip()) for m in regex.finditer(cleaned))
        cleaned = regex.sub(" ", cleaned)
    cleaned = WHITESPACE.sub(" ", cleaned).strip()
    return (cleaned, removed) if return_removed else cleaned


def _load_csv(path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def build_model_dataset(fake_csv="Fake.csv", true_csv="True.csv"):
    """Ham ISOT dosyalarından notebook'taki işlenmiş veri setini üretir.

    Adımlar: boş metinleri at -> aynı ham metinleri at -> kaynak temizliği ->
    temizlik sonrası boş kalanları at -> temizlik sonrası kopyaları at.
    Dönüş: (veri, adım raporu)
    """
    df = pd.concat([_load_csv(fake_csv).assign(label=1),
                    _load_csv(true_csv).assign(label=0)], ignore_index=True)
    report = [("Başlangıç", len(df))]
    data = df[["title", "text", "subject", "date", "label"]].copy()
    data["raw_text"] = data["text"].map(prepare_raw_text)

    data = data[data["raw_text"] != ""]
    report.append(("Boş metinler çıkarıldıktan sonra", len(data)))

    data = data.drop_duplicates(subset="raw_text", keep="first")
    report.append(("Aynı ham metinler çıkarıldıktan sonra", len(data)))

    data["clean_text"] = data["raw_text"].map(clean_source_cues)
    data = data[data["clean_text"] != ""]
    report.append(("Temizlik sonrası boş kalanlar çıkarıldıktan sonra", len(data)))

    data = data.drop_duplicates(subset="clean_text", keep="first")
    report.append(("Temizlik sonrası kopya olanlar çıkarıldıktan sonra", len(data)))

    report_df = pd.DataFrame(report, columns=["Adım", "Kalan haber"])
    return data.reset_index(drop=True), report_df


def make_split(df: pd.DataFrame) -> pd.Series:
    """Notebook'taki eğitim/test bölünmesini üretir (%80/%20, stratified, random_state=42)."""
    train_idx, test_idx = train_test_split(
        df.index, test_size=TEST_SIZE, stratify=df["label"], random_state=RANDOM_STATE)
    split = pd.Series("train", index=df.index)
    split.loc[test_idx] = "test"
    return split


if __name__ == "__main__":
    tests = {
        "WASHINGTON (Reuters) - The Senate voted on Tuesday.": "The Senate voted on Tuesday.",
        "He told Reuters the vote was close.": "He told Reuters the vote was close.",
        "The photo shows the crowd. Via social media posts, people reacted.":
            "The photo shows the crowd. Via social media posts, people reacted.",
        "Trump spoke on Monday.Featured image via Getty Images": "Trump spoke on Monday.",
        "Talks ended. (Reporting by John Smith; Editing by Ann Lee)": "Talks ended.",
    }
    for original, expected in tests.items():
        result = clean_source_cues(original)
        assert result == expected, (original, result)
    print("Temizleme fonksiyonu birim testleri geçti:", len(tests), "test")
