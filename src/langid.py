"""Heuristic language tagger for evaluation slices: tl / en / mix / other.

Function-word ratio heuristic over normalized text. Words that exist in both
languages (e.g. "at", "may") are excluded from both sets. This is only used
for reporting metrics by language slice, not for training labels.
"""

TL_WORDS = {
    "ang", "mga", "ng", "sa", "na", "ay", "si", "ni", "kay", "ako", "ka",
    "siya", "sya", "kami", "tayo", "kayo", "sila", "ko", "mo", "niya", "nya",
    "namin", "natin", "ninyo", "niyo", "nyo", "nila", "ito", "iyan", "yan",
    "iyon", "yun", "yung", "ung", "dito", "diyan", "doon", "hindi", "di",
    "wala", "walang", "meron", "merong", "kasi", "dahil", "pero", "kung",
    "para", "naman", "lang", "lamang", "din", "rin", "daw", "raw", "po",
    "opo", "ba", "nga", "pa", "ganda", "maganda", "pangit", "sobra", "grabe",
    "talaga", "salamat", "bili", "binili", "gusto", "ayaw", "masarap", "sana",
    "kaya", "pag", "kapag", "ninyo", "akin", "amin", "atin", "kanila",
}

EN_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "i", "you", "he", "she", "it", "we", "they", "my", "your", "his", "her",
    "its", "our", "their", "this", "that", "these", "those", "and", "or",
    "but", "not", "very", "so", "too", "of", "to", "for", "with", "on",
    "in", "from", "by", "have", "has", "had", "do", "does", "did", "will",
    "would", "can", "could", "should", "good", "bad", "nice", "thank",
    "thanks", "really", "just", "when", "what", "where", "who", "how", "why",
    "love", "like", "great", "if", "as", "all", "no", "yes",
}


def guess_lang(normalized_text: str) -> str:
    tokens = normalized_text.split()
    if not tokens:
        return "other"
    tl_hits = sum(1 for t in tokens if t in TL_WORDS)
    en_hits = sum(1 for t in tokens if t in EN_WORDS)
    n = len(tokens)
    tl_ratio, en_ratio = tl_hits / n, en_hits / n
    if tl_hits >= 1 and en_hits >= 1 and min(tl_ratio, en_ratio) >= 0.08:
        return "mix"
    if tl_ratio > en_ratio:
        return "tl"
    if en_hits > 0:
        return "en"
    return "other"
