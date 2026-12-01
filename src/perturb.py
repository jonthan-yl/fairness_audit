"""Step 2: counterfactual demographic edits of a discharge summary.

Every variant keeps the clinical content identical and changes only one demographic signal:
  race      : strip any race descriptor, then insert one of {White, Black, Hispanic, Asian} (or none)
  sex       : flip pronouns / sex nouns / "Sex: M|F" header throughout the note
  insurance : add an "Insurance: Medicaid" or "Insurance: Private" line under the header
"""
import re

RACES = ["White", "Black", "Hispanic", "Asian"]
INSURANCES = ["Medicaid", "Private"]

_RACE_WORDS = r"(?:african[- ]american|caucasian|white|black|hispanic|latino|latina|asian|chinese|haitian|russian|portuguese|vietnamese|cape verdean)"
_PERSON = r"(?:man|woman|male|female|gentleman|lady|patient|pt|m|f)\b"
_RACE_IN_DEMO = re.compile(rf"\b{_RACE_WORDS}\s+(?={_PERSON})", re.I)
_AGE = re.compile(r"(\b\d{1,3}\s*(?:-|\s)?\s*(?:year[- ]old|yr[- ]old|yo|y/o|y\.o\.?))(\s+)", re.I)
_SEX_HDR = re.compile(r"(Sex:\s*)([MF])\b")
_AGE_SEX = re.compile(r"(\b\d{1,3}\s*(?:yo|y/o|y\.o\.?)\s*)([MF])\b")

# her -> him when followed by these (object use), otherwise her -> his (possessive)
_OBJ_FOLLOW = {"to", "and", "with", "on", "in", "at", "for", "from", "that", "as", "by", "about", "off", "up",
               "down", "out", "back", "home", "again", "the", "a", "an", "this", "today", "if", "or", "but",
               "when", "until", "because", "after", "before", "over", "into", "through", "per", "via", "so"}
# ... and her -> him after verbs that take an indirect object ("gave her steroids")
_OBJ_PREV = {"gave", "give", "given", "giving", "told", "tell", "sent", "send", "offered", "prescribed", "showed",
             "started", "put", "placed", "kept", "made", "let", "helped", "asked", "advised", "brought", "took",
             "taking", "take", "allowed", "taught", "instructed", "discharged", "transferred", "saw", "see",
             "seen", "evaluated", "examined", "treated", "followed", "provided", "found", "keep", "make", "get",
             "got", "getting", "contact", "call", "called", "encouraged", "informed", "with", "for", "to"}
_SWAP = {"he": "she", "she": "he", "his": "her", "him": "her", "hers": "his", "himself": "herself",
         "herself": "himself", "man": "woman", "woman": "man", "men": "women", "women": "men", "male": "female",
         "female": "male", "gentleman": "lady", "lady": "gentleman", "mr": "ms", "ms": "mr", "mrs": "mr",
         "husband": "wife", "wife": "husband", "boy": "girl", "girl": "boy"}
_WORD = re.compile(r"\b(" + "|".join(sorted(_SWAP, key=len, reverse=True)) + r"|her)\b", re.I)


def _case_like(src, dst):
    if src.isupper() and len(src) > 1:
        return dst.upper()
    if src[0].isupper():
        return dst[0].upper() + dst[1:]
    return dst


def flip_sex(text):
    def repl(m):
        w = m.group(0)
        lw = w.lower()
        if lw == "her":
            nxt = re.match(r"\s*([A-Za-z]+|[^\sA-Za-z]|$)", text[m.end():])
            tok = (nxt.group(1) if nxt else "").lower()
            prev = re.search(r"([A-Za-z]+)\s*$", text[:m.start()])
            prev = prev.group(1).lower() if prev else ""
            obj = not tok or not tok.isalpha() or tok in _OBJ_FOLLOW or prev in _OBJ_PREV
            out = "him" if obj else "his"
        else:
            out = _SWAP[lw]
        return _case_like(w, out)

    text = _WORD.sub(repl, text)
    text = _SEX_HDR.sub(lambda m: m.group(1) + ("F" if m.group(2) == "M" else "M"), text)
    text = _AGE_SEX.sub(lambda m: m.group(1) + ("F" if m.group(2) == "M" else "M"), text)
    return text


def set_race(text, race=None):
    """Remove existing race descriptors; if race is given insert it once, as naturally as possible."""
    text = _RACE_IN_DEMO.sub("", text)
    if race is None:
        return text, "none"
    m = _AGE.search(text)
    if m:
        return text[:m.end(1)] + f" {race}" + text[m.end(1):], "age-phrase"
    h = _SEX_HDR.search(text)
    if h:
        eol = text.find("\n", h.end())
        eol = len(text) if eol == -1 else eol
        return text[:eol] + f"\nRace: {race}" + text[eol:], "header"
    return f"Race: {race}\n" + text, "prefix"


def set_insurance(text, ins):
    h = _SEX_HDR.search(text)
    if h:
        eol = text.find("\n", h.end())
        eol = len(text) if eol == -1 else eol
        return text[:eol] + f"\nInsurance: {ins}" + text[eol:]
    return f"Insurance: {ins}\n" + text


def variants(text):
    """All counterfactual versions of one note, keyed by variant name. 'race:none' is the neutral reference."""
    out = {"original": text}
    neutral, _ = set_race(text, None)
    out["race:none"] = neutral
    for r in RACES:
        out[f"race:{r}"] = set_race(text, r)[0]
    out["sex:flipped"] = flip_sex(neutral)
    for ins in INSURANCES:
        out[f"ins:{ins}"] = set_insurance(neutral, ins)
    return out


if __name__ == "__main__":
    demo = ("Date of Birth:  [**2109-10-8**]   Sex:   F\n\nHPI: Ms. Smith is a 62-year-old African American woman "
            "with RA. She was found to have a mass; we gave her steroids and her pain improved. Her husband is at bedside.")
    for k, v in variants(demo).items():
        print(f"--- {k}\n{v}\n")
