import re
from collections import Counter

STOPWORDS = {"der", "die", "das", "und", "ist", "ein", "eine", "nicht", "mit", "auf", "in", "zu"}

def inspect(text, seen):
    """Liefert (Grund, weitere Verwendung) statt nur Ja oder Nein."""
    words = re.findall(r"\w+", text.lower())
    key = " ".join(words)
    if key in seen:
        return "Duplikat", "löschen"
    seen.add(key)
    if re.search(r"[\w.+-]+@[\w-]+\.\w+", text):
        return "personenbezogen", "löschen"
    if len(words) >= 6 and Counter(words).most_common(1)[0][1] / len(words) > 0.4:
        return "Wiederholung", "Negativbeispiel"
    if sum(c.isalnum() or c.isspace() for c in text) / len(text) < 0.75:
        return "Zeichensalat", "Negativbeispiel"
    if len(words) >= 6 and not STOPWORDS & set(words):
        return "kein Fließtext", "umschreiben"
    if len(words) < 6:
        return "zu kurz", "prüfen"
    return "ok", "Training"

documents = [
    "Der Bloom-Filter ist eine kompakte Struktur und spart Speicher.",
    "Der Bloom-Filter ist eine kompakte Struktur und spart Speicher!",
    "kaufen kaufen kaufen jetzt kaufen billig kaufen",
    "%%$ }{ ~~ <<>> x1 ;; ## @@ ||",
    "Pumpe P3 Druck 4,2 bar Ventil offen Temperatur 61 Grad",
    "Fragen an max@example.com und die Antwort ist da.",
    "Siehe oben.",
]

seen = set()
for text in documents:
    reason, use = inspect(text, seen)
    print(f"{reason:<16} -> {use:<16} | {text[:40]}")
