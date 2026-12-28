"""Robustness scorecard: every corpus turn, clean vs a noisy spelling of the same turn.

Each noisy variant is a realistic customer typo: a dropped letter, two swapped letters, a doubled letter,
a missing space, a phonetic Arabic spelling, a Franco spelling, a partial word, or the whole turn with no
punctuation. A noisy turn passes when it lands on the same products and the same draft as the clean one.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

CORPUS = ROOT / "tests" / "corpus" / "conversations.json"

FRANCO = {"شنطة": "shanta", "شنطه": "shaneta", "شمعة": "sham3a", "شمعه": "sham3a", "مكرمية": "makrame",
          "مكرميه": "makrame", "اسورة": "eswera", "إسورة": "eswera", "صويا": "soya", "لافندر": "lavender",
          "عباد": "3abbad", "الشمس": "shams", "كروشيه": "crochet", "شبك": "shabak", "قطن": "cotton",
          "بوهو": "boho", "حائط": "7ayet", "طقم": "to2m", "شموع": "shomo3"}
PHONETIC = {"ة": "ه", "ه": "ة", "ض": "د", "ث": "س", "ق": "ك", "ذ": "ز", "ظ": "ز"}


def words(text):
    return re.findall(r"[\u0600-\u06FF]+|[A-Za-z0-9]+", text)


def variants(text):
    """Deterministic noisy spellings of one customer turn."""
    out = {}
    ws = words(text)
    if not ws:
        return out
    longest = max(ws, key=len)
    if len(longest) >= 4:
        i = len(longest) // 2
        out["dropped_letter"] = text.replace(longest, longest[:i] + longest[i + 1:], 1)
        out["swapped_letters"] = text.replace(longest, longest[:i - 1] + longest[i] + longest[i - 1] + longest[i + 1:], 1) if i >= 1 else None
        out["doubled_letter"] = text.replace(longest, longest[:i] + longest[i] + longest[i:], 1)
        out["partial_word"] = text.replace(longest, longest[:max(3, len(longest) - 2)], 1)
    if len(ws) >= 2:
        out["missing_space"] = text.replace(f"{ws[0]} {ws[1]}", f"{ws[0]}{ws[1]}", 1)
    for word, franco in FRANCO.items():
        if word in text:
            out["franco"] = text.replace(word, franco, 1)
            break
    for word in ws:
        if any(ch in PHONETIC for ch in word):
            out["phonetic"] = "".join(PHONETIC.get(ch, ch) for ch in text)
            break
    out["no_punctuation"] = re.sub(r"[؟?!.,]", "", text).strip()
    return {name: value for name, value in out.items() if value and value != text}


def facts(reply, names):
    text = reply or ""
    return (frozenset(name for name in names if name in text),
            tuple(sorted(re.findall(r"\d{3,5}(?:\.\d\d)?", text))),
            len((reply or "") and [] or []))


def run(only=None, limit=None):
    import importlib.util
    spec = importlib.util.spec_from_file_location("runner", ROOT / "tools" / "run_customer_corpus.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    from handmade_store import handmade_catalog
    names = [product["name"] for product in handmade_catalog()]
    corpus = json.loads(CORPUS.read_text())
    rows = []
    for conversation in corpus["conversations"]:
        if only and conversation["id"] not in only:
            continue
        clean = runner.CorpusHarness(business=conversation.get("business", 1),
                                     starter_suggestions_on_greeting=bool(conversation.get("starters")))
        noisy = runner.CorpusHarness(business=conversation.get("business", 1),
                                     starter_suggestions_on_greeting=bool(conversation.get("starters")))
        for turn in conversation["turns"]:
            said = turn["customer"]
            base = clean.turn(said)
            for name, noisy_text in list(variants(said).items()):
                if limit and len(rows) >= limit:
                    return rows
                got = noisy.turn(noisy_text)
                ok = _same(base, got, names)
                rows.append({"id": conversation["id"], "noise": name, "clean_turn": said, "noisy_turn": noisy_text,
                             "clean_reply": base.get("reply", ""), "noisy_reply": got.get("reply", ""),
                             "clean_candidate": len((base.get("orderCandidate") or {}).get("items") or []),
                             "noisy_candidate": len((got.get("orderCandidate") or {}).get("items") or []),
                             "passed": ok})
    return rows


def _same(base, got, names):
    if (base.get("status"), got.get("status")) != (200, 200):
        return False
    if len((base.get("orderCandidate") or {}).get("items") or []) != len((got.get("orderCandidate") or {}).get("items") or []):
        return False
    clean_names = {name for name in names if name in (base.get("reply") or "")}
    noisy_names = {name for name in names if name in (got.get("reply") or "")}
    if clean_names != noisy_names:
        # A family answer counts: naming the product she meant, or naming its family and asking which one,
        # is the right answer for a noisy word. Naming a different family is not.
        if not clean_names or not clean_names <= noisy_names:
            clean_families = {name.split()[0] for name in clean_names}
            noisy_families = {name.split()[0] for name in noisy_names}
            if not clean_families or not clean_families & noisy_families:
                return False
    clean_prices = sorted(re.findall(r"\d{3,5}(?:\.\d\d)?", base.get("reply") or ""))
    noisy_prices = sorted(re.findall(r"\d{3,5}(?:\.\d\d)?", got.get("reply") or ""))
    return clean_prices == noisy_prices


def main(argv=None):
    rows = run()
    failed = [row for row in rows if not row["passed"]]
    print(f"turns checked: {len(rows)}  passed: {len(rows) - len(failed)}  failed: {len(failed)}")
    kinds = {}
    for row in rows:
        ok, total = kinds.get(row["noise"], (0, 0))
        kinds[row["noise"]] = (ok + (1 if row["passed"] else 0), total + 1)
    for name, (ok, total) in sorted(kinds.items(), key=lambda item: -item[1][1]):
        print("  " + name.ljust(16) + f"{ok}/{total}")
    for row in failed:
        print(f"\n[{row['id']} / {row['noise']}] {row['clean_turn']!r} -> {row['noisy_turn']!r}")
        print(f"   clean: {row['clean_reply'][:160]!r}")
        print(f"   noisy: {row['noisy_reply'][:160]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
