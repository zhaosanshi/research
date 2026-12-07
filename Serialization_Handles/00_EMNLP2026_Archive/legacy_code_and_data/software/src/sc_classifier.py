"""
Unified parser-compliance and three-tier diagnostic classifier.

Parser compliance is raw direct parse only. For JSON this is
json.loads(output.strip()). For XML this is ElementTree.fromstring on the raw
string. No code-fence stripping, fragment extraction, virtual-root wrapping, or
schema repair is part of compliance.

SDR = count(A raw_parseable AND B not raw_parseable) / count(A raw_parseable)

The optional diagnostic uses exactly three labels:
  raw_parseable
  fragment_parseable
  no_parseable_fragment
"""
import json
import re
import xml.etree.ElementTree as ET


def direct_parse_json(output):
    """Return parsed JSON object/array or None."""
    try:
        obj = json.loads((output or "").strip())
        if isinstance(obj, (dict, list)):
            return obj
    except Exception:
        pass
    return None


def direct_parse_xml(output):
    """Return parsed XML element or None."""
    try:
        return ET.fromstring((output or "").strip())
    except Exception:
        return None


def is_compliant_json(output, baseline_output=None):
    """Raw JSON parser compliance."""
    return direct_parse_json(output) is not None


def is_compliant_xml(output, baseline_output=None):
    """Raw XML parser compliance."""
    return direct_parse_xml(output) is not None


def _find_json_fragments(text):
    """Find parseable JSON object/array fragments in text."""
    fragments = []
    decoder = json.JSONDecoder()
    text = text or ""
    for opener in ("{", "["):
        idx = 0
        while idx < len(text):
            pos = text.find(opener, idx)
            if pos == -1:
                break
            try:
                obj, end = decoder.raw_decode(text, pos)
                if isinstance(obj, (dict, list)):
                    fragments.append(obj)
                idx = end
            except Exception:
                idx = pos + 1
    return fragments


def _find_xml_fragments(text):
    """Find parseable XML-tagged fragments in text."""
    fragments = []
    text = text or ""
    pattern = r"<([a-zA-Z_][a-zA-Z0-9_]*)(?:\s[^>]*)?>.*?</\1>"
    for m in re.finditer(pattern, text, re.DOTALL):
        try:
            fragments.append(ET.fromstring(m.group(0)))
        except Exception:
            pass
    return fragments


def classify_three_tier_json(output, baseline_output=None):
    """Return raw_parseable, fragment_parseable, or no_parseable_fragment."""
    if direct_parse_json(output) is not None:
        return "raw_parseable"
    if _find_json_fragments(output):
        return "fragment_parseable"
    return "no_parseable_fragment"


def classify_three_tier_xml(output, baseline_output=None):
    """Return raw_parseable, fragment_parseable, or no_parseable_fragment."""
    if direct_parse_xml(output) is not None:
        return "raw_parseable"
    if _find_xml_fragments(output):
        return "fragment_parseable"
    return "no_parseable_fragment"


def compute_sdr(evaluations, fmt="json", condition="B_das_continuous"):
    """Compute SDR and three-tier diagnostic counts."""
    is_compliant = is_compliant_json if fmt == "json" else is_compliant_xml
    classify = classify_three_tier_json if fmt == "json" else classify_three_tier_xml

    a_eff = 0
    n_disrupted = 0
    tier_counts = {}

    for e in evaluations:
        a_out = e["A_no_intervention"]["output"]
        b_out = e[condition]["output"]
        if is_compliant(a_out, a_out):
            a_eff += 1
            if not is_compliant(b_out, a_out):
                n_disrupted += 1
            tier = classify(b_out, a_out)
            tier_counts[tier] = tier_counts.get(tier, 0) + 1

    sdr = n_disrupted / a_eff * 100 if a_eff else 0
    return sdr, a_eff, n_disrupted, tier_counts


if __name__ == "__main__":
    import glob
    import os
    import sys

    base = sys.argv[1] if len(sys.argv) > 1 else "."
    fmt_arg = sys.argv[2] if len(sys.argv) > 2 else "json"

    pattern = "v4_multistep_*_results.json"
    files = sorted(glob.glob(os.path.join(base, pattern)))
    files += sorted(glob.glob(os.path.join(base, pattern.replace("_results", "_evalonly_results"))))

    seen = {}
    for path in files:
        bn = os.path.basename(path)
        is_xml = "base-xml" in bn
        if fmt_arg == "json" and is_xml:
            continue
        if fmt_arg == "xml" and not is_xml:
            continue
        key = bn.replace("_evalonly_results", "_results")
        if key not in seen or "evalonly" not in bn:
            seen[key] = path

    for key in sorted(seen):
        path = seen[key]
        with open(path) as f:
            d = json.load(f)
        sdr, a_eff, n_dis, tiers = compute_sdr(d["evaluations"], fmt_arg)
        bn = os.path.basename(path)
        tag = "(eval)" if "evalonly" in bn else ""
        print("%-65s SDR=%5.1f%%  a_eff=%2d  disrupted=%2d  %s %s" % (
            bn[:65], sdr, a_eff, n_dis, tiers, tag))
