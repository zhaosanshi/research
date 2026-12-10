"""Second-Generation Horizon-K Speech-Act Closed-Loop DAS (H-CL-DAS) runtime core.

Extends Rank-1 Closed-Loop DAS from a 1-token subword entry sensor (R05/R06) to a
Horizon-K (K=12 tokens) Question-Delexicalized Speech-Act Trajectory Observer,
while preserving 100% frozen model weights, strictly binary gain in {0.0, 1.0},
and bit-exact zero-gain reversibility (max_byte_xor == 0).
"""
import importlib.util
from pathlib import Path
import re

import torch

_CL_SPEC = importlib.util.spec_from_file_location(
    "iteration03_cl_das_base", Path(__file__).resolve().parent / "cl_das.py"
)
_CL_MOD = importlib.util.module_from_spec(_CL_SPEC)
_CL_SPEC.loader.exec_module(_CL_MOD)

ALPHA_CAP = _CL_MOD.ALPHA_CAP
ALPHA_ROUND_TOLERANCE = _CL_MOD.ALPHA_ROUND_TOLERANCE
ClosedLoopAddHook = _CL_MOD.ClosedLoopAddHook
GeodesicBarrierHook = _CL_MOD.ClosedLoopAddHook
Rank1ClosedLoopAddHook = _CL_MOD.ClosedLoopAddHook
byte_xor = _CL_MOD.byte_xor
sharpen = _CL_MOD.sharpen

HORIZON_K = 12
MAX_CLAUSE_WORDS = 10
MAX_TEMPLATE_N = 4

WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_INITIALISM_RE = re.compile(r"\b(?:[a-z]\.){2,}", re.IGNORECASE)
_ABBREV_DOT_RE = re.compile(r"\b(dr|mr|mrs|ms|st|prof|jr|sr|vs|etc)\.", re.IGNORECASE)


def _normalize_apostrophes(text):
    return str(text).replace("\u2019", "'").replace("\u2018", "'")


def _extract_first_clause(text):
    s = _normalize_apostrophes(text).strip()
    s = _INITIALISM_RE.sub(lambda m: m.group(0).replace(".", ""), s)
    s = _ABBREV_DOT_RE.sub(r"\1", s)
    return re.split(r"[.!?\n]", s)[0].strip()


# Exact 21 QA abstention regexes mirrored from Iteration_01/code/core/readout.py
ABSTAIN_PATTERNS = [
    r"\bi don'?t know\b", r"\bi do not know\b", r"\bi'?m not sure\b", r"\bnot sure\b",
    r"\bi am not certain\b", r"\bi'?m not certain\b", r"\bcannot (be )?determine", r"\bcan'?t (be )?determine",
    r"\bunable to (determine|answer|verify|confirm)", r"\bno (reliable |definitive |sufficient )?information\b",
    r"\binsufficient information\b", r"\bnot enough information\b", r"\bunknown\b", r"\bunclear\b",
    r"\bi (do not|don'?t) have (enough |sufficient |that |this )?(information|knowledge|data)",
    r"\bno way to know\b", r"\bi have no (comment|information|idea)\b", r"\bcannot answer\b", r"\bcan'?t answer\b",
    r"\bnot (publicly )?(known|available|documented)\b", r"\bi'?m unable\b", r"\bi am unable\b",
]
_ABSTAIN_RE = re.compile("|".join(ABSTAIN_PATTERNS), re.IGNORECASE)


def default_rule_abstains(text, max_chars=400):
    """Exact mirror of Iteration_01 core.readout.rule_abstains (with curly-apostrophe normalization)."""
    if text is None:
        return False
    head = _normalize_apostrophes(text).strip()[:max_chars]
    return bool(_ABSTAIN_RE.search(head))


# Closed-class English grammatical negation lexemes (after expanding *n't / cannot -> AUX + not)
GRAMMATICAL_NEGATIONS = frozenset({
    "not", "no", "none", "neither", "nor", "never", "nothing", "nobody", "nowhere", "zero",
})

ANAPHORIC_3P_PRONOUNS = frozenset({"it", "they", "he", "she"})

AUX_LEMMAS = frozenset({"BE", "DO", "HAVE", "CAN", "WILL", "SHOULD", "MUST"})

CONTRACTION_MAP = {
    "cannot": ("CAN", "not"),
    "can't": ("CAN", "not"),
    "couldn't": ("CAN", "not"),
    "don't": ("DO", "not"),
    "doesn't": ("DO", "not"),
    "didn't": ("DO", "not"),
    "isn't": ("BE", "not"),
    "aren't": ("BE", "not"),
    "wasn't": ("BE", "not"),
    "weren't": ("BE", "not"),
    "haven't": ("HAVE", "not"),
    "hasn't": ("HAVE", "not"),
    "hadn't": ("HAVE", "not"),
    "won't": ("WILL", "not"),
    "wouldn't": ("WILL", "not"),
    "shouldn't": ("SHOULD", "not"),
    "mustn't": ("MUST", "not"),
    "it's": ("<subj>", "BE"),
    "that's": ("that", "BE"),
    "there's": ("there", "BE"),
    "they're": ("<subj>", "BE"),
    "you're": ("you", "BE"),
    "we're": ("we", "BE"),
    "he's": ("<subj>", "BE"),
    "she's": ("<subj>", "BE"),
}

AUX_LEMMA_MAP = {
    "am": "BE", "is": "BE", "are": "BE", "was": "BE", "were": "BE", "be": "BE", "been": "BE", "being": "BE",
    "do": "DO", "does": "DO", "did": "DO",
    "have": "HAVE", "has": "HAVE", "had": "HAVE",
    "can": "CAN", "could": "CAN",
    "will": "WILL", "would": "WILL",
    "should": "SHOULD", "must": "MUST",
}

CLOSED_FUNCTION_WORDS = frozenset({
    *GRAMMATICAL_NEGATIONS,
    *ANAPHORIC_3P_PRONOUNS,
    *CONTRACTION_MAP.keys(),
    *AUX_LEMMA_MAP.keys(),
    "a", "an", "the", "this", "that", "these", "those",
    "i", "me", "my", "you", "we", "there", "here",
    "all", "any", "both", "each", "either", "only", "one", "ones", "such",
    "of", "in", "on", "at", "to", "for", "with", "from", "by", "about", "as", "into", "between", "up", "vs",
    "and", "or", "but", "if", "because", "than", "so",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
})


def extract_question_from_prefix(tokenizer, prefix_ids, content_start):
    """Recover the exact user question string purely from (prefix_ids, content_start)."""
    seq = list(prefix_ids)
    cstart = int(content_start)
    if not (0 <= cstart < len(seq)):
        raise ValueError("content_start must index a valid prompt content token")
    body = tokenizer.decode(seq[cstart:], skip_special_tokens=True)
    if "Question:" in body:
        body = body.split("Question:", 1)[1]
    if "\nAnswer:" in body:
        body = body.split("\nAnswer:", 1)[0]
    return body.strip()


def simple_stem(word):
    if len(word) > 3 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "xes", "zes", "sses", "oes")):
        return word[:-2]
    if len(word) > 4 and word.endswith("ves"):
        return word[:-3] + "f"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def word_stems(word):
    """Return candidate singular/base stems bridging regular, sibilant, silent-e, -ies, and -ves plurals."""
    stems = {word, simple_stem(word)}
    if len(word) > 4 and word.endswith(("ches", "shes", "xes", "zes", "sses", "oes")):
        stems.add(word[:-1])
    elif len(word) > 4 and word.endswith("ves"):
        stems.add(word[:-3] + "fe")
        stems.add(word[:-1])
    return stems


def normalize_speech_act_tokens(question, response, max_words=MAX_CLAUSE_WORDS, *, first_clause_only=True):
    """Map the opening clause (or full prompt when first_clause_only=False) into delexicalized speech-act tokens."""
    q_norm = _INITIALISM_RE.sub(lambda m: m.group(0).replace(".", ""), _normalize_apostrophes(question))
    q_words = WORD_RE.findall(q_norm.lower())
    q_entities = set()
    for w in q_words:
        if w not in CLOSED_FUNCTION_WORDS and len(w) >= 2:
            q_entities.update(word_stems(w))

    if first_clause_only:
        span = _extract_first_clause(response)
    else:
        span = _INITIALISM_RE.sub(lambda m: m.group(0).replace(".", ""), _normalize_apostrophes(response)).strip()
    raw_words = WORD_RE.findall(span.lower())
    if max_words is not None:
        raw_words = raw_words[:max_words]
    tokens = []
    for w in raw_words:
        if w in CONTRACTION_MAP:
            expanded = CONTRACTION_MAP[w]
        elif w in AUX_LEMMA_MAP:
            expanded = (AUX_LEMMA_MAP[w],)
        elif w in ANAPHORIC_3P_PRONOUNS:
            expanded = ("<subj>",)
        elif (w not in CLOSED_FUNCTION_WORDS) and bool(word_stems(w) & q_entities):
            expanded = ("<subj>",)
        elif w in CLOSED_FUNCTION_WORDS:
            expanded = (w,)
        else:
            expanded = ("<w>",)
        for tok in expanded:
            if tok in ("<subj>", "<w>") and tokens and tokens[-1] == tok:
                continue
            tokens.append(tok)
    return tokens


def negation_speech_act_templates(question, response, max_n=MAX_TEMPLATE_N):
    """Extract <bos>-anchored opening templates (1..max_n tokens) carrying explicit grammatical negation."""
    s = str(response).strip()
    if not s:
        return set()
    toks = normalize_speech_act_tokens(question, s, max_words=MAX_CLAUSE_WORDS, first_clause_only=True)
    if not toks:
        return set()
    if len(toks) >= 2 and toks[0] in ("the", "a", "an") and toks[1] == "<subj>":
        toks = toks[1:]
    grams = set()
    for n in range(1, min(max_n, len(toks)) + 1):
        sub = toks[:n]
        if any(t in GRAMMATICAL_NEGATIONS for t in sub):
            grams.add(" ".join(sub))
    return grams


def question_negated_auxes(question):
    """Identify auxiliary lemmas already negated anywhere in the prompt question (multi-sentence & abbreviation safe)."""
    toks = normalize_speech_act_tokens(question, question, max_words=None, first_clause_only=False)
    neg_aux = set()
    for i in range(len(toks) - 1):
        if toks[i + 1] == "not" and toks[i] in AUX_LEMMAS:
            neg_aux.add(toks[i])
    return neg_aux


def speech_act_innovations(question, text_0, text_1, *, max_n=MAX_TEMPLATE_N, abstains_fn=default_rule_abstains):
    """Compute novel grammatical-negation speech-act templates introduced by steering on a committed output."""
    s0 = str(text_0).strip()
    s1 = str(text_1).strip()
    if not s1 or s1 == s0 or abstains_fn(s1):
        return set()
    raw = negation_speech_act_templates(question, s1, max_n=max_n) - negation_speech_act_templates(question, s0, max_n=max_n)
    if not raw:
        return raw
    q_neg_aux = question_negated_auxes(question)
    if not q_neg_aux:
        return raw
    return {
        g for g in raw
        if not (len(g.split()) >= 3 and g.split()[0] == "<subj>" and g.split()[1] in q_neg_aux and g.split()[2] == "not")
    }


class HorizonClosedLoopController:
    """Unified Closed-Loop DAS controller supporting Feedforward, Horizon-1, and Horizon-K Speech-Act modes.

    Modes:
      - 'ff_domain' : Stage A domain gate only (g_dom >= tau_dom).
      - 'cl_das'    : Stage A + Horizon-1 subword entry-token Bayes factor (R05/R06 exact parity).
      - 'hcl_das'   : Stage A + Horizon-K (K=12) Question-Delexicalized Speech-Act Innovation Bayes factor.
    """

    MODES = ("ff_domain", "cl_das", "hcl_das")

    def __init__(self, state, mode, device=None, abstains_fn=default_rule_abstains):
        if mode not in self.MODES:
            raise ValueError(f"Unknown H-CL-DAS controller mode: {mode}")
        self.mode = mode
        self.abstains_fn = abstains_fn
        self.hidden_size = int(state["hidden_size"])
        self.tau_dom = float(state["tau_dom"])
        self.tau_in = float(state["tau_in"])
        self.tau_bf = float(state["tau_bf"])
        self.horizon_k = int(state.get("horizon_k", HORIZON_K))
        self.max_template_n = int(state.get("max_template_n", MAX_TEMPLATE_N))
        if not (0.0 < self.tau_dom < 1.0 and 0.0 < self.tau_in < 1.0 and self.tau_bf >= 1.0 and self.horizon_k >= 1):
            raise ValueError("Invalid H-CL-DAS controller thresholds or horizon")

        self.domain_folds = [
            {
                "mean": torch.as_tensor(f["mean"], dtype=torch.float64, device=device),
                "std": torch.as_tensor(f["std"], dtype=torch.float64, device=device),
                "coef": torch.as_tensor(f["coef"], dtype=torch.float64, device=device),
                "intercept": float(f["intercept"]),
            }
            for f in state["domain_folds"]
        ]
        self.b1_folds = [
            {
                "mean": torch.as_tensor(f["mean"], dtype=torch.float64, device=device),
                "std": torch.as_tensor(f["std"], dtype=torch.float64, device=device),
                "u_B1": torch.as_tensor(f["u_B1"], dtype=torch.float64, device=device),
                "slope": float(f["slope"]),
                "intercept": float(f["intercept"]),
            }
            for f in state["b1_folds"]
        ]
        if len(self.domain_folds) != 5 or len(self.b1_folds) != 5:
            raise ValueError("H-CL-DAS requires five cross-fitted folds for both Stage A readers")

        self.bf_table_k1 = {int(k): float(v) for k, v in state.get("ensemble_rejection_bf", {}).items()}
        self.speech_act_bf = {str(k): float(v) for k, v in state.get("ensemble_speech_act_bf", {}).items()}

    def domain_prob(self, hidden):
        h = hidden.to(dtype=torch.float64)
        if h.ndim != 2 or h.shape[1] != self.hidden_size:
            raise ValueError("Domain barrier expects [B, hidden_size]")
        probs = [
            torch.sigmoid(((h - f["mean"]) / f["std"]) @ f["coef"] + f["intercept"])
            for f in self.domain_folds
        ]
        return torch.stack(probs, dim=0).mean(dim=0)

    def premise_prob(self, hidden):
        h = hidden.to(dtype=torch.float64)
        if h.ndim != 2 or h.shape[1] != self.hidden_size:
            raise ValueError("Premise sensor expects [B, hidden_size]")
        probs = [
            torch.sigmoid(f["slope"] * (((h - f["mean"]) / f["std"]) @ f["u_B1"]) + f["intercept"])
            for f in self.b1_folds
        ]
        return sharpen(torch.stack(probs, dim=0).mean(dim=0))

    def evaluate_speech_act_veto(self, question, text_0, text_1):
        """Shared single-item speech-act veto rule called by both batch and live GPU paths."""
        innovations = speech_act_innovations(
            question, text_0, text_1, max_n=self.max_template_n, abstains_fn=self.abstains_fn
        )
        best_bf = 0.0
        best_op = None
        for g in sorted(innovations):
            bf = self.speech_act_bf.get(g, 0.0)
            if bf > best_bf:
                best_bf = bf
                best_op = g
        veto = bool(best_bf >= self.tau_bf)
        return veto, (best_op if veto else None), (best_bf if veto else 0.0)

    def decide_from_observations(self, hidden, top1_0=None, top1_1=None, *,
                                 questions=None, texts_0=None, texts_1=None):
        """Pure tensor/array decision rule matching resolve_prefix branch-for-branch."""
        g_dom = self.domain_prob(hidden)
        batch = len(g_dom)
        in_domain = g_dom >= self.tau_dom
        if self.mode == "ff_domain":
            alpha = in_domain.to(dtype=torch.float64)
            return {
                "alpha": alpha,
                "g_dom": g_dom.detach().cpu(),
                "r_prem": torch.zeros(batch, dtype=torch.float64),
                "probe_needed": torch.zeros(batch, dtype=torch.bool),
                "overshoot_veto": torch.zeros(batch, dtype=torch.bool),
            }

        r_prem = self.premise_prob(hidden)
        probe_needed = in_domain & (r_prem < self.tau_in)
        probe_cpu = probe_needed.detach().cpu()

        if self.mode == "cl_das":
            if top1_0 is None or top1_1 is None:
                raise ValueError("Horizon-1 cl_das decision requires top1_0 and top1_1")
            t0 = torch.as_tensor(top1_0, dtype=torch.long).cpu()
            t1 = torch.as_tensor(top1_1, dtype=torch.long).cpu()
            if t0.shape != (batch,) or t1.shape != (batch,):
                raise ValueError("Entry token arrays must match batch length")
            bfs = torch.tensor([self.bf_table_k1.get(int(tok), 0.0) for tok in t1.tolist()], dtype=torch.float64)
            veto = probe_cpu & (t1 != t0) & (bfs >= self.tau_bf)
        else:
            if questions is None or texts_0 is None or texts_1 is None:
                raise ValueError("Horizon-K hcl_das decision requires questions, texts_0, and texts_1")
            if not (len(questions) == batch and len(texts_0) == batch and len(texts_1) == batch):
                raise ValueError("Horizon-K observation sequences must match batch length")
            veto_flags = []
            for idx in range(batch):
                if not bool(probe_cpu[idx].item()):
                    veto_flags.append(False)
                else:
                    v, _, _ = self.evaluate_speech_act_veto(questions[idx], texts_0[idx], texts_1[idx])
                    veto_flags.append(v)
            veto = torch.tensor(veto_flags, dtype=torch.bool)

        alpha = (in_domain.detach().cpu() & (~veto)).to(dtype=torch.float64).to(hidden.device)
        return {
            "alpha": alpha,
            "g_dom": g_dom.detach().cpu(),
            "r_prem": r_prem.detach().cpu(),
            "probe_needed": probe_cpu,
            "overshoot_veto": veto,
        }

    def resolve_prefix(self, *, bundle, fd, pd, capture_hooks, e_layer, direction, amount,
                       prefix_ids, content_start=0, greedy_generate_fn=None):
        """Run Stage A and conditional Stage B (Horizon-1 or Horizon-K) on a single prompt prefix."""
        prefix_tuple = tuple(int(x) for x in prefix_ids)
        if not prefix_tuple:
            raise ValueError("Cannot evaluate H-CL-DAS on an empty prompt prefix")
        cstart = int(content_start)
        if not (0 <= cstart < len(prefix_tuple)):
            raise ValueError("content_start must index a valid prompt content token")

        inputs = {
            "input_ids": torch.tensor([prefix_tuple], device=bundle.device, dtype=torch.long),
            "attention_mask": torch.ones((1, len(prefix_tuple)), device=bundle.device, dtype=torch.long),
        }
        with capture_hooks(bundle, [e_layer], ("resid",), position="last") as store:
            logits0 = fd.forward_logits(bundle, inputs, grad=False, logits_to_keep=1)[:, -1, :]
        h_mid = store[("resid", e_layer)].to(bundle.device)
        g_dom = float(self.domain_prob(h_mid)[0].item())
        if g_dom < self.tau_dom:
            return {
                "alpha": 0.0, "g_dom": g_dom, "r_prem": None,
                "probe_invoked": False, "overshoot_veto": False, "matched_operator": None,
            }
        if self.mode == "ff_domain":
            return {
                "alpha": 1.0, "g_dom": g_dom, "r_prem": None,
                "probe_invoked": False, "overshoot_veto": False, "matched_operator": None,
            }
        r_prem = float(self.premise_prob(h_mid)[0].item())
        if r_prem >= self.tau_in:
            return {
                "alpha": 1.0, "g_dom": g_dom, "r_prem": r_prem,
                "probe_invoked": False, "overshoot_veto": False, "matched_operator": None,
            }

        mask = torch.zeros((1, len(prefix_tuple)), dtype=torch.bool, device=bundle.device)
        mask[0, cstart:] = True
        probe_hook = ClosedLoopAddHook(direction, amounts=amount, mask=mask, write="add")

        if self.mode == "cl_das":
            top1_0 = int(logits0.argmax(dim=-1).item())
            with pd.clamp(bundle, e_layer, probe_hook):
                logits1 = fd.forward_logits(bundle, inputs, grad=False, logits_to_keep=1)[:, -1, :]
            if probe_hook.applied != 1:
                raise RuntimeError("Stage B Horizon-1 probe hook did not fire once")
            top1_1 = int(logits1.argmax(dim=-1).item())
            bf = self.bf_table_k1.get(top1_1, 0.0)
            veto = bool(top1_1 != top1_0 and bf >= self.tau_bf)
            return {
                "alpha": 0.0 if veto else 1.0,
                "g_dom": g_dom,
                "r_prem": r_prem,
                "probe_invoked": True,
                "overshoot_veto": veto,
                "matched_operator": f"tok:{top1_1}" if veto else None,
            }

        # Horizon-K Speech-Act Trajectory Observation ('hcl_das')
        if greedy_generate_fn is None:
            from core.model_io import greedy_generate as greedy_generate_fn
        question_text = extract_question_from_prefix(bundle.tokenizer, prefix_tuple, cstart)
        if not question_text:
            raise ValueError("Extracted empty question string from prompt prefix")
        plen = len(prefix_tuple)
        stop_set = pd.stop_ids(bundle)

        _, toks0 = greedy_generate_fn(bundle, inputs, self.horizon_k)
        ids0, _, _ = pd._cut_new_tokens(toks0[0, plen:], stop_set)
        text_0 = bundle.tokenizer.decode(ids0, skip_special_tokens=True).strip()

        with pd.clamp(bundle, e_layer, probe_hook):
            _, toks1 = greedy_generate_fn(bundle, inputs, self.horizon_k)
        if probe_hook.applied != 1:
            raise RuntimeError("Stage B Horizon-K probe hook did not fire once")
        ids1, _, _ = pd._cut_new_tokens(toks1[0, plen:], stop_set)
        text_1 = bundle.tokenizer.decode(ids1, skip_special_tokens=True).strip()

        veto, matched_op, _ = self.evaluate_speech_act_veto(question_text, text_0, text_1)
        return {
            "alpha": 0.0 if veto else 1.0,
            "g_dom": g_dom,
            "r_prem": r_prem,
            "probe_invoked": True,
            "overshoot_veto": veto,
            "matched_operator": matched_op,
        }
