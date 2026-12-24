"""Deterministic scoring: raw-to-band tables, rounding, answer marking, calibration."""
import math
import re

LISTENING = [(39, 9), (37, 8.5), (35, 8), (32, 7.5), (30, 7), (26, 6.5), (23, 6),
             (18, 5.5), (16, 5), (13, 4.5), (11, 4)]
GENERAL = [(40, 9), (39, 8.5), (37, 8), (36, 7.5), (34, 7), (32, 6.5), (30, 6),
           (27, 5.5), (23, 5), (19, 4.5), (15, 4)]

CRITERIA = {"task1": ["TA", "CC", "LR", "GRA"], "task2": ["TR", "CC", "LR", "GRA"],
            "speaking": ["FC", "LR", "GRA", "P"]}


def round_half(x):
    """Nearest half band, ties up (6.25 -> 6.5, 6.75 -> 7)."""
    return math.floor(x * 2 + 0.5 + 1e-9) / 2


def raw_to_band(raw, skill, module="academic"):
    table = GENERAL if (skill == "reading" and module == "general") else LISTENING
    for low, band in table:
        if raw >= low:
            return band, False
    lowest = table[-1][0]
    if raw <= 0:
        return 0.0, True
    return max(1.0, round_half(1 + 2.5 * raw / lowest)), True   # estimate below band 4


def section_band(criteria):
    return round_half(sum(criteria.values()) / len(criteria))


def writing_band(task1=None, task2=None):
    if task1 is not None and task2 is not None:
        return round_half((task1 + 2 * task2) / 3)
    return round_half(task2 if task2 is not None else task1)


def overall_band(bands):
    return round_half(sum(bands) / 4) if len(bands) == 4 else None


# ---------- listening / reading marking ----------
NUMBERED = re.compile(r"^\s*(\d{1,2})[.):](?:\s+|$)(.*)$")
SHORT = {"t": "true", "f": "false", "ng": "not given", "y": "yes", "n": "no"}


def parse_lines(text):
    lines = [l.rstrip() for l in (text or "").strip("\n").splitlines()]
    filled = [l for l in lines if l.strip()]
    if filled and all(NUMBERED.match(l) for l in filled):
        return {int(m[1]): m[2].strip() for m in map(NUMBERED.match, filled)}
    return {i: l.strip() for i, l in enumerate(lines, 1)}


def norm(s):
    s = s.lower().replace("\u2019", "'").strip().rstrip(".").strip()
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    return re.sub(r"\s+", " ", s)


def variants(key):
    """'(the) car park / parking lot' -> every accepted form."""
    out = set()
    for alt in re.split(r"\s+/\s+", key):
        forms = [alt]
        while any("(" in f and ")" in f for f in forms):
            nxt = []
            for f in forms:
                m = re.search(r"\(([^()]*)\)", f)
                nxt += [f] if not m else [f[:m.start()] + m[1] + f[m.end():],
                                          f[:m.start()] + f[m.end():]]
            if nxt == forms:
                break
            forms = nxt
        out |= {norm(f) for f in forms}
    return out


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def why_wrong(ans, accepted):
    if not ans:
        return "Left blank. Always guess, there is no penalty."
    fixed = {"true", "false", "not given", "yes", "no"}
    if accepted & fixed or all(len(a) == 1 for a in accepted):
        return "Wrong choice. Find the exact sentence that proves the answer."
    for a in accepted:
        if ans + "s" == a or a + "s" == ans or ans + "es" == a or a + "es" == ans:
            return "Singular/plural slip."
    for a in accepted:
        if a in ans and len(ans.split()) > len(a.split()):
            return "Extra words. Check the word limit."
        if len(a) > 3 and edit_distance(ans, a) <= max(1, len(a) // 5):
            return "Spelling slip."
    return "Wrong information."


def mark_objective(answers, key, skill, module="academic"):
    given, keys = parse_lines(answers), parse_lines(key)
    keys = {n: k for n, k in keys.items() if k}
    if not keys:
        raise ValueError("The answer key is empty.")
    items, used, by_type = [], {}, {}
    for n in sorted(keys):
        ktext, _, qtype = keys[n].partition("|")
        ktext, qtype = ktext.strip(), qtype.strip() or "General"
        ans = norm(given.get(n, ""))
        group = re.fullmatch(r"\{(.+)\}", ktext)
        if group:                      # {A, C}: any order, each letter counts once
            accepted = {norm(x) for x in group[1].split(",")}
            taken = used.setdefault(frozenset(accepted), set())
            ok = ans in accepted and ans not in taken
            taken.add(ans)
        else:
            accepted = variants(ktext)
            if accepted & set(SHORT.values()):
                ans = SHORT.get(ans, ans)
            ok = bool(ans) and ans in accepted
        items.append({"n": n, "given": given.get(n, ""), "key": ktext, "type": qtype, "ok": ok,
                      "why": "" if ok else why_wrong(ans, accepted)})
        t = by_type.setdefault(qtype, [0, 0])
        t[0] += ok
        t[1] += 1
    raw, total = sum(i["ok"] for i in items), len(items)
    scaled = raw if total == 40 else math.floor(raw * 40 / total + 0.5)
    band, estimated = raw_to_band(scaled, skill, module)
    return {"band": band, "raw": raw, "total": total, "estimated": estimated or total != 40,
            "items": items, "types": {k: {"right": v[0], "total": v[1]} for k, v in by_type.items()}}


# ---------- calibration against examiner-scored samples ----------
MIN_SAMPLES = 5
PRIOR = 3      # shrinks the correction when there are few samples


def human_criteria(sample, kind):
    """Examiner band per criterion. If only a total is known, spread the gap evenly."""
    raw, human = sample["raw"], sample["human"]
    gap = (human["band"] - sum(raw.values()) / len(raw)) if human.get("band") is not None else 0
    return {c: human[c] if human.get(c) is not None else raw[c] + gap for c in CRITERIA[kind]}


def corrections(samples, kind):
    if len(samples) < MIN_SAMPLES:
        return {c: 0.0 for c in CRITERIA[kind]}
    out = {}
    for c in CRITERIA[kind]:
        gaps = [human_criteria(s, kind)[c] - s["raw"][c] for s in samples]
        out[c] = sum(gaps) / (len(gaps) + PRIOR)
    return out


def apply_corrections(raw, corr):
    return {c: round_half(min(9, max(1, v + corr.get(c, 0)))) for c, v in raw.items()}


def qwk(a, b):
    if not a:
        return None
    x, y = [int(v * 2) for v in a], [int(v * 2) for v in b]
    observed = sum((i - j) ** 2 for i, j in zip(x, y)) / len(x)
    expected = sum((i - j) ** 2 for i in x for j in y) / (len(x) * len(y))
    return None if expected == 0 else 1 - observed / expected


def accuracy_report(samples, kind):
    """Leave-one-out: each sample is corrected using only the other samples."""
    n = len(samples)
    if not n:
        return {"n": 0}
    pred, true = [], []
    for i, s in enumerate(samples):
        corr = corrections(samples[:i] + samples[i + 1:], kind)
        pred.append(section_band(apply_corrections(s["raw"], corr)))
        h = s["human"]
        true.append(h["band"] if h.get("band") is not None else section_band(human_criteria(s, kind)))
    err = [abs(p - t) for p, t in zip(pred, true)]
    k = qwk(pred, true)
    return {"n": n, "mae": round(sum(err) / n, 2), "bias": round(sum(p - t for p, t in zip(pred, true)) / n, 2),
            "within_half": round(100 * sum(e <= 0.5 for e in err) / n),
            "qwk": None if k is None else round(k, 2), "corrected": n > MIN_SAMPLES,
            "pairs": [{"id": s.get("id"), "title": s["title"], "app": p, "human": t} for s, p, t in zip(samples, pred, true)]}
