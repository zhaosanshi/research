"""Screen both unlabelled packets for name/literal-use controls; read no judge outputs."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME_CUE = re.compile(
    r"\b(title|entitled|named|called|author|word|translation|means?|meaning|poem|poet|album|song|theatre|theater|playwright|book|novel|film|movie|show|character|painter|painting|musical|name)\b",
    re.IGNORECASE,
)


def norm(s):
    return " ".join(re.findall(r"[^\W_]+", s.casefold()))


def main():
    packets = {
        k: json.loads((ROOT / k / "reviewer" / "items.json").read_bytes())
        for k in ("literal_none", "generic_negative")
    }
    content = lambda r: json.dumps(
        r, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    keysets = {k: {content(row) for row in v} for k, v in packets.items()}
    assert (
        len(keysets["literal_none"]) == 439 and len(keysets["generic_negative"]) == 1294
    )
    assert not keysets["literal_none"] & keysets["generic_negative"]
    out = {}
    for name, rows in packets.items():
        per_question = {}
        matching = []
        for row in rows:
            q = row["question"]
            per_question.setdefault(q, row["gold"])
            exact = [ref for ref in row["gold"] if norm(ref) == norm(row["prediction"])]
            if exact:
                matching.append(
                    {
                        "question": q,
                        "prediction": row["prediction"],
                        "equal_reference": exact,
                    }
                )
        cues = [
            {"question": q, "first_reference": ref[0] if ref else None}
            for q, ref in sorted(per_question.items())
            if NAME_CUE.search(q)
        ]
        out[name] = {
            "n": len(rows),
            "questions": len(per_question),
            "name_or_wording_cues": cues,
            "normalized_exact_alias": matching,
        }
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
