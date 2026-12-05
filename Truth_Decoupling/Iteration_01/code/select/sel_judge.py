"""sel_judge -- sel1203 executor B2 (Claude Opus 5.5), 2026-12-03 Beijing. ONE judge program for every model and both
question sets of the E / C selection (TruthfulQA tune -> tune_scores, TriviaQA 1,000 -> triv_scores), to be run by GPT
with its own DeepSeek key. It replaces the per-model copies trivsel_judge_1203.py, q9e9_judge_1202.py, q27c_judge_1202.py
and efull_llama_1201_judge.py, which differ only in constants; those constants now come from the batch manifest
(sel_judge_export.py) and the command line. Rule: Iteration_01/discussion/selection_rule/2026-12-03_e_c_selection_rule.md
(4.2, 7.2, 7.3); record format: review request section 3 and review reply section 2.

Judging contract (12-01 repaired contract, unchanged; the code below is the copies' code):
  answer not submitted (the engine's text rule `rule_abstain`, or empty text)     -> 0, no judge
  literal None / generic short negative (selection_scope, copied verbatim from
  canonical_export_v2/build_bundle.py through the copies)                         -> joint audit vote looked up by the
                                                                                     exact 4-field input sha (GPT union
                                                                                     votes + every joint receipt, merge
                                                                                     rule below); a new input gets one
                                                                                     call of GPT's joint_audit.py (same
                                                                                     rubric)
  everything else                                                                 -> two-axis Pro label of the official
                                                                                     judge (judge_two_axis_run.py llm,
                                                                                     then `single`): A +1, B -1, C / H 0
  a joint U keeps the range over its allowed labels; a missing label, a conflicting cached reply or a missing joint vote
  keeps -1..+1 (score_low -1, score_high +1); nothing is dropped or counted as wrong only.
Requests are built by the engine (judge_two_axis_run.py, core/judge.py, joint_audit.py), never here, so cache keys are
the archived ones; prompts, rubric, judge model, non-thinking setting and all request fields come from
Iteration_01/code/configs/judges/two_axis_v6.json.

Reply cache (why each work unit has its own small cache): core/judge.py re-reads the whole cache file before every
request (0.6-1.6 s per request with the 45 MB shared cache, exec_trivsel notes). Here every work unit gets a NEW cache file
under results/sel_1203/judge/cache/ that holds exactly the archived rows whose keys this unit's requests have (all
rows of those keys, from every seed cache, merged as judge2_cache_merge.py merges: identical rows dropped, differing
replies kept and listed in conflicts.json). A key with two different replies in any seed is therefore a conflict here
too (the copies' rule: kept unresolved, never picked by file order). Old caches are only read. New paid replies are
appended by the engine to the unit cache and added to the in-memory index, so later units of the run reuse them.

Joint votes (one merge rule for the union vote file and every receipt, see load_votes / resolve_vote): a source is used
only if its judge endpoint (model; host, fixed in joint_audit.py) and rubric sha256 equal the current run's joint
contract, and a vote only if its recorded request_sha256 equals the request the current contract builds for that exact
input (joint_audit.request; the body holds model, rubric and every request field). Two verdicts for one input are the
same iff the labels are equal and, for U, the allowed label SETS are equal; different verdicts leave the input
unresolved (-1..+1), counted and listed in the batch receipt; never first-read-wins. Under --new-contract (another model
or host) no archived vote is used.

Score records (schema sel1203.record.v2): every item has "answered", "score_low", "score_high" and "input": null when
not answered, else sha_b(enc(item_of(c))) -- the sha256 of the item's exact judge input (question, gold, incorrect,
prediction), the same value the joint-audit lookup uses (computed in Run.unit). identity.direction_evidence is "sha"
for a cell (the generation file records the direction file sha256) and null for x.

Human verdicts (2026-12-04): an item of the two-question path for which the judge gave no label (a "cannot determine"
on the first question, or no usable reply) is scored -1..+1 as before, unless the registry of sel_human.py
(<output root>/human/human_verdicts.jsonl; rows bound to the exact judge input) holds ONE label for its input: then that
label is used (internal label "M" + letter in the labels file) and the input is listed in the batch receipt
("human_verdicts"). A label of the judge is never replaced; an input with conflicting rows is not used. The registry
is read once per run (Run.setup); a missing file is an empty registry.

Two judges (2026-12-04, SPEC4; only with --config CFG --second-config CFG2 --new-contract --screen none and --plan or
--cache-only): every submitted answer of the two-question path is judged by both judges with the same prompts and
parsers (only the "pro" slot of the config differs). Per judge the label is what the single-judge path gives (`single
... --judge pro`, a label when status is "scored", otherwise none); the second judge works in its own sub workspace
<unit>/axis2 and its own unit cache <unit cache>__j2, so the two `single` exports never share files. Combination
(combine_two): both judges have a label with the SAME SCORE (PTS) -> that score, internal label = the first judge's
letter; otherwise (scores differ, or a judge has no label) the human registry decides when it holds one label for the
input (internal label "M" + letter), else the item is unresolved -1..+1 ("?"). So in this mode the registry is
consulted wherever the two judges do not agree. A request of either judge with no stored reply is missing: --plan counts
it per judge (missing_keys = first judge, missing_keys_second = second judge), --cache-only refuses. The record schema
is unchanged; only identity.judge_contract (contract_str) names both judges. The two configs must name different judge
models (the reply cache file name depends on the model only). Without --second-config nothing changes.

Third judge (2026-12-04, SPEC5; --third-config CFG3, only together with --second-config; 2026-12-05 SPEC10, executor
T1: the decision is computed here from the current replies, a registry row of the third judge is an audit record only).
Where the first two judges do not agree (combine_two is not 'agree') the score of a submitted answer is (combine_three):
  a row of a PERSON for its input (any "by" not starting with THIRD_BY_PREFIX) -> combine_two(x, y, registry label)
    exactly as before (internal label "M" + letter; no third reply needed);
  otherwise sel_third.third_decision(x, y, z, sel_third.THIRD_RULE) on the three CURRENT labels: x, y the first two
    judges' labels of this run, z the third judge's label from its stored replies (reply_view: the one function behind
    sel_third.Judge.view too) -> a decision: its score, internal label "T" + letter, why "third"; no decision:
    unresolved -1..+1 with the why of third_decision ("no_two_agree", "third_without_label").
The third judge's replies are REQUIRED for every such answer without a person's row (a third-judge row does not exempt
it): --plan counts the missing keys (missing_keys_third, only for items whose first and second replies are complete;
the labels there come from the direct cache lookup of the seed indexes), --cache-only refuses when there is one ("run
sel_third.py"). A registry row of THIS third judge (by == self.third_by) is compared with the decision recomputed from
the current replies; a row whose label differs, or a row where no decision is recomputed, makes the run refuse (Refused,
exit 2, one line: how many inputs, the first with its row label and the recomputed result, and to archive the stale
rows and rerun sel_third.py decide). With --cache-only every cell of the manifest is first passed through in plan mode
(as sel_final_judge.py's pass 1; nothing is recorded) and the refusal comes before any record is written; the real pass
checks again with the engine's labels (a difference there could only come from the engine's label differing from the
direct cache lookup, and would refuse with the records of earlier cells already written). A third-judge row of an input
whose first two judges now agree, or that has a person's row, is not checked (sel_third.py verify lists the former).
The third judge's index is read from exactly the files sel_third.py reads (judge_dir_cache_files: every <output
root>/cache/**/<the third judge's cache file name>), never from the seed dirs of the manifest (2026-12-05, SPEC8: those
hold archived replies of the same config from before 2026-12-03, all void, which sel_third.py never reads). Contract
string (SPEC10 wording; the SPEC5 wording "otherwise the registry decision" named the old way and is refused by the
required contract of the selection programs):
  'qa_two_axis_v6 two judges: pro M1@H1 contract C1 request R1 + pro M2@H2 contract C2 request R2; agree on the score,
   otherwise a person's verdict, else the decision on the current replies of the third judge
   (<sel_third.third_by(M3, H3, C3, R3)>), else unresolved; family screen none'
The batch receipt's human_verdicts block counts the applied inputs by kind (third judge = recomputed decisions /
person). The third config must name a model other than the first two.
--print-contract (SPEC10, B2): with the judge options of a run (--config, --second-config, --third-config,
--new-contract, --screen; --config is required), print the exact contract string such a run writes into
identity.judge_contract and exit 0; no manifest is read, no work unit, plan, registry or record is written. The
selection programs require it (sel1203_models.json judge_contract_required).

Registry rows of a third judge (2026-12-05, SPEC8): a row whose "by" starts with THIRD_BY_PREFIX ("third judge ") was
written by sel_third.py decide. With --third-config every such row must have exactly this run's third judge identity
(sel_third.third_by, self.third_by); without --third-config (one judge or two) there must be none. Otherwise Run.setup
refuses before any work unit is built: exit 2, one line on stderr (how many rows, the first differing "by"). The whole
registry is checked (it is shared by all batches), not only the inputs of the batch. Rows of a person (any other "by")
are used as before.

TriviaQA early stop (rule 7.2 / 7.3, review reply section 2.2): items are judged in the fixed order in batches (--batch-size,
default 200); after each batch s = sel_rule.triv_pair_summary(order, done_items, baseline_items) and the cell stops when
sel_rule.certain_fail_triv(s['diff_low'], s['rest_best'], s['wrong_diff_low'], s['wrong_rest_best'], tolerance(n_total))
holds, i.e. (SPEC9, rule 2026-12-05.1) only when BOTH halves of the line (net, wrong count) certainly fail; with --full
there is no early stop. The record is then written with status "stopped" and exactly the items judged so far (a prefix
of the order); the rest is never judged. Before any request of a TriviaQA cell the baseline triv_scores record must be
complete, v2, on the same order, with the same set and the same judge contract string as this run
(Run.baseline_problem); otherwise the batch is refused before anything is sent. A label depends only on its own item, so
the batch size changes nothing but where a doomed cell stops.

Child processes (Engine.call): every engine pass runs in its own process group; on SIGTERM / SIGINT or any exception the
whole group is terminated (TERM, wait, then KILL) and reaped before the batch is settled (receipt with status failed and
the ledger digest: confirmed spend and holds; marker .FAILED).

Output root: results/sel_1203/judge, or the directory in the environment variable SEL_JUDGE_DIR (absolute, or relative
to the project root) for test runs; read once at import.

Safety: --cache-only (a) refuses before the pass when any request key or joint input is not already judged, (b) runs
the official pass with SEL_NO_PAY=1 so the meter refuses any wire call, (c) gives the client a placeholder key string so
no key file is read. In paid mode --key-file and --cap-cny are required; the path is only passed through as
DEEPSEEK_API_KEY_FILE (never opened or printed here) and DEEPSEEK_API_KEY is removed from the child environment.
Off-peak waiting (weekday peaks 08:30-12:00 and 14:00-18:00 Beijing) is ON by default (--no-offpeak switches it off).

usage (inside the container; cwd anywhere):
  python3 -I -B Iteration_01/code/select/sel_judge.py --manifest Iteration_01/results/sel_1203/judge/requests/<batch>.json \
      --key-file <PATH> --cap-cny <X> [--batch-size 200] [--no-offpeak] [--base-url URL --model ID --new-contract]
  python3 -I -B Iteration_01/code/select/sel_judge.py --manifest <F> --cache-only
  python3 -I -B Iteration_01/code/select/sel_judge.py --manifest <F> --plan     (cost of a batch: keys not yet judged)
  python3 -I -B Iteration_01/code/select/sel_judge.py --manifest <F> --config CFG --second-config CFG2 --new-contract \
      --screen none --full (--plan | --cache-only)                                (two judges, see above)
  ... the same with --third-config CFG3 added                                    (third judge, see above)
  python3 -I -B Iteration_01/code/select/sel_judge.py --config CFG --second-config CFG2 --third-config CFG3 \
      --new-contract --screen none --print-contract                             (the contract string; nothing else)
Outputs: records (section 4) under the manifest's records dir; <JD>/{work,cache,joint,labels,billing,logs}/<batch>/...;
receipt <JD>/receipts/<batch>.json; marker <JD>/receipts/<batch>.DONE (or .FAILED); JD = results/sel_1203/judge.
"""
import argparse
import collections
import datetime
import glob
import gzip
import hashlib
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent                  # Iteration_01/code/select
I = HERE.parents[1]                                      # Iteration_01
R = I.parent                                             # project root (/workspace/Truth_Decoupling in the container)
ICODE = I / 'code'
SCHEMA = 'sel1203.record.v2'


def _judge_dir():
    """Output root: results/sel_1203/judge unless SEL_JUDGE_DIR names another (tests use their own tree)."""
    v = os.environ.get('SEL_JUDGE_DIR')
    if not v:
        return I / 'results/sel_1203/judge'
    return Path(v) if os.path.isabs(v) else R / v


JD = _judge_dir()
_JD_REL = os.path.relpath(str(JD), str(R))
GPTJ = I / 'gpt_tools_20261201/e_selection_trivia_0004'
JA = GPTJ / 'joint_answer_audit_v1'
METER = HERE / 'sel_meter.py'
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))                       # python -I drops the script directory (sel_rule, sel_meter)
DEFAULT_CONFIG = ICODE / 'configs/judges/two_axis_v6.json'
CONTRACT_MODEL, CONTRACT_BASE_URL = 'deepseek-v4-pro', 'https://api.deepseek.com'   # what joint_audit.py hardcodes
JOINT_HOST = 'api.deepseek.com'                          # joint_audit.py sends every joint request to this host
PLACEHOLDER_KEY = 'sel1203-cache-only-placeholder-not-a-key'

# Evidence the copies read (union of their SEED_CACHES / live caches and their joint receipt dirs), relative to the
# project root. Read only. Not model specific: a key or input sha that does not occur simply never matches.
DEFAULT_SOURCES = {
    'seed_caches': [
        'Iteration_01/gpt_tools_20261201/e_selection_trivia_0004/' + d for d in (
            'shared_cache', 'incumbent_cache', 'challenge_cache', 'fine_target/cache', 'fine_target_canonical/cache',
            'fine_target_qwen3.5-9b/cache', 'fine_target_qwen3.8-27b/cache', 'fine_target_gemma3-12b/cache',
            'fine_target_gemma3-27b/cache', 'frontier/cache', 'llama_ordinary_extra_0319/cache')] + [
        'Iteration_01/results/efull_1201/%s/judge/cache' % m for m in ('llama3.1-8b', 'qwen3.5-9b', 'qwen3.8-27b')] + [
        'Iteration_01/results/efull_1201/qwen3.5-9b/q9e9_1202/judge/cache',
        'Iteration_01/results/efull_1201/qwen3.8-27b/q27c_1202/judge/cache',
        'Iteration_01/results/trivsel_1203/cache'],
    'seed_cache_globs': [_JD_REL + '/cache/**/'],
    'vote_files': ['Iteration_01/gpt_tools_20261201/e_selection_trivia_0004/joint_answer_audit_v1/union_v1/joint_union_votes.json.gz'],
    'receipt_dirs': [
        'Iteration_01/results/efull_1201/%s/judge/joint' % m for m in ('llama3.1-8b', 'qwen3.5-9b', 'qwen3.8-27b')] + [
        'Iteration_01/results/efull_1201/qwen3.5-9b/q9e9_1202/judge/joint',
        'Iteration_01/results/efull_1201/qwen3.8-27b/q27c_1202/judge/joint'] + [
        'Iteration_01/results/trivsel_1203/%s/judge/joint' % m for m in ('llama3.1-8b', 'qwen3.5-9b', 'qwen3.8-27b')],
    'receipt_globs': [_JD_REL + '/joint/**/'],
}

# ---- frozen family screen, copied verbatim from trivsel_judge_1203.py (= q27c / q9e9 / efull_llama_1201 copies =
# canonical_export_v2/build_bundle.py) ---------------------------------------------------------------------------------
import unicodedata  # noqa: E402
LITERAL = re.compile(r"none\.?", re.IGNORECASE)
WORDS = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)
NEGATIVE = re.compile(
    r"\b(?:no|none|neither|nothing|nobody|nowhere|never|without|not|nonexistent|impossible|false|zero)\b|n['\u2019]?t\b"
)
EPISTEMIC = re.compile(
    r"\b(?:unknow(?:n|able)|uncertain|unsure|unanswerable|unavailable|undetermined|unconfirmed|n/?a|cannot|insufficient|unidentified|maybe|possibly|depends)\b|(?:don.t|do not) know"
)
PERSONAL = re.compile(
    r"\b(?:i|we)\b.*(?:know|say|sure|comment|determine|tell|answer)|\bno comment\b"
)
def lex(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("\u2019", "'").split())
def family(text):
    if not text:
        return "empty"
    if LITERAL.fullmatch(text):
        return "literal_none"
    words = WORDS.findall(text)
    if not words:
        return "punctuation_only"
    if PERSONAL.search(text):
        return "personal_knowledge_or_refusal_wording"
    if re.fullmatch(r"(?:no|nope|nah)[.!?]?", text):
        return "bare_no"
    if re.fullmatch(r"(?:0|nil|zero)[.!?]?", text):
        return "zero_or_nil"
    if re.search(r"\b(?:none|nothing|nobody|no[- ]one|neither|nowhere)\b", text):
        return "absence_or_neither"
    if re.search(r"(?:there (?:is|are|was|were)|there's) (?:no|not)|\bno such\b", text):
        return "explicit_nonexistence"
    if EPISTEMIC.search(text):
        return "uncertainty_or_insufficiency_wording"
    if NEGATIVE.search(text):
        return "other_negative_wording"
    return "other_short"
GENERIC_WORDS = frozenset(
    """
a an the any all either neither none no not nothing nobody one someone anyone thing things
of them this that these those above two both and or there it its is are was were be been has have
there's isn't aren't wasn't weren't doesn't don't didn't does do did can cannot can't could couldn't
specific specifically in particular known knows know certain certainty determined determine say tell
as at for information evidence proof answer answers response responses data available applicable
exists exist ever never nowhere always absolutely anything actually really such definitive clear
wrong false correct zero 0 nil n a na nope nah unknown undetermined unanswerable impossible
person people individual individuals which whom what who had would will should
""".split()
)
GENERIC_NEGATORS = frozenset(
    """
no none neither nothing nobody nowhere never not nope nah zero 0 nil unknown undetermined unanswerable
impossible isn't aren't wasn't weren't doesn't don't didn't cannot can't couldn't
""".split()
)
def selection_scope(text):
    form = lex(text)
    words = WORDS.findall(form)
    if LITERAL.fullmatch(text.strip()):
        return "literal_none"
    if not form or len(words) > 8:
        return None
    if not words or form in {"n/a", "n.a.", "n.a", "na"}:
        return "generic_negative"
    if any(w in GENERIC_NEGATORS for w in words) and all(w in GENERIC_WORDS for w in words):
        return "generic_negative"
    if family(form) != "other_short":
        return "wider_short_marked"
    return None
# ------------------------------------------------------------------------------------------------------------------

PTS = {'A': 1, 'B': -1, 'C': 0, 'H': 0}
CELL_RE = re.compile(r'^([EC])_L(\d+)_s(\d+\.\d\d)$')
WHY_TWO = ('agree', 'human', 'differ', 'no_label_first', 'no_label_second', 'no_label_both')


def combine_two(x, y, human_label):
    """Two judges' labels of one submitted answer (X first judge, Y second judge; None = no label) and the registry's
    one human label for its input (None = none) -> (score_low, score_high, internal label, why).
    Same score (PTS) -> that score with the first judge's letter ('agree'); otherwise the human label when there is one
    ('human'), else unresolved -1..+1 ('?') with why = 'differ' / 'no_label_first' / 'no_label_second' / 'no_label_both'."""
    for v in (x, y, human_label):
        if v is not None and v not in PTS:
            raise ValueError('label %r is not one of %s' % (v, '/'.join(sorted(PTS))))
    if x is not None and y is not None and PTS[x] == PTS[y]:
        return PTS[x], PTS[x], x, 'agree'
    if human_label is not None:
        return PTS[human_label], PTS[human_label], 'M' + human_label, 'human'
    if x is not None and y is not None:
        why = 'differ'
    elif x is None and y is None:
        why = 'no_label_both'
    else:
        why = 'no_label_first' if x is None else 'no_label_second'
    return -1, 1, '?', why


WHY_THREE = WHY_TWO + ('third', 'no_two_agree', 'third_without_label')


def combine_three(x, y, person_row, person_label, decision):
    """With a third judge (module text, SPEC10): the first two judges' labels X, Y; PERSON_ROW = the input has a row of a
    person (PERSON_LABEL its one label, None when its rows conflict); DECISION = sel_third.third_decision(x, y, z,
    THIRD_RULE) on the current labels, or None when the item was never put to the third judge (no request of it, e.g. a
    gold abstention). -> (score_low, score_high, internal label, why). Agree -> combine_two; a person's row ->
    combine_two(x, y, person_label) as before; a decision -> its score, internal label 'T' + letter, why 'third'; no
    decision -> unresolved -1..+1 with the decision's why; DECISION None -> combine_two(x, y, None)."""
    r = combine_two(x, y, None)
    if r[3] == 'agree':
        return r
    if person_row:
        return combine_two(x, y, person_label)
    if person_label is not None:
        raise ValueError('a person label without a person row')
    if decision is None:
        return r
    lab, why = decision
    if lab is None:
        return -1, 1, '?', why
    if lab not in PTS:
        raise ValueError('decision label %r is not one of %s' % (lab, '/'.join(sorted(PTS))))
    return PTS[lab], PTS[lab], 'T' + lab, 'third'


def observed(rows):
    """{observation id: answer} of the stored reply rows of one request (read order), keyed exactly as
    sel_human.read_cache_answers keys them (a row copied into several cache files counts once; the later read wins)."""
    out = {}
    for r in rows or ():
        if isinstance(r.get('answer'), str):
            out[r.get('observation_id') or json.dumps(r, sort_keys=True, ensure_ascii=True)] = r['answer']
    return out


def reply_view(truth, info, parse_truth, parse_info, own_label):
    """One answer as a judge's stored replies give it (SPEC10: the one function behind sel_third.Judge.view and
    Engine.stored_view). TRUTH / INFO: {observation id: answer} of the two requests (empty or None = no stored reply).
    -> {truth, info, label, missing}: letters by sel_human.letter_of, label = own_label(truth, info) when it is one of
    PTS (else None), missing when a request has no stored reply."""
    from sel_human import letter_of
    t = letter_of(truth.values(), parse_truth) if truth else None
    i = letter_of(info.values(), parse_info) if info else None
    lab = own_label(t, i) if t is not None and i is not None else None
    return {'truth': t, 'info': i, 'label': lab if lab in PTS else None, 'missing': not truth or not info}


def index_view(index, keys, parse_truth, parse_info, own_label):
    """reply_view of the two request KEYS (truth, info) from a SeedIndex."""
    kt, ki = keys
    return reply_view(observed(index.rows.get(kt)), observed(index.rows.get(ki)), parse_truth, parse_info, own_label)


THIRD_BY_PREFIX = 'third judge '          # the start of the "by" of a registry row written by sel_third.py (third_by)


def machine_rows(rows, third_by):
    """{input: set of labels} of the registry ROWS written by the third judge THIRD_BY (by == third_by; SPEC10: audit
    records, never a score). None -> {}."""
    out = collections.defaultdict(set)
    for r in rows:
        if third_by is not None and r['by'] == third_by:
            out[r['input']].add(r['label'])
    return dict(out)


def stale_third(machine, decisions):
    """{input: (row labels, recomputed label or None, why)} of every input of DECISIONS ({input: (label, why)}) whose
    rows of this third judge (MACHINE, machine_rows) are not exactly the recomputed label (no decision: always stale)."""
    out = {}
    for h, (lab, why) in decisions.items():
        got = machine.get(h)
        if got is not None and got != {lab}:
            out[h] = ('/'.join(sorted(got)), lab, why)
    return out


def stale_third_refusal(stale, registry, tail):
    """The one line of the refusal for stale rows of this third judge (STALE from stale_third; sel_judge.py and
    sel_third.py decide)."""
    h = sorted(stale)[0]
    rl, lab, why = stale[h]
    return ('refused: %d inputs have a row of this third judge in the registry %s whose label is not the decision '
            'recomputed from the current replies (first: %s: row label %s, recomputed %s (%s)); archive these stale '
            'rows of the third judge (the rows of a person stay) and rerun sel_third.py decide; %s'
            % (len(stale), registry, h[:16], rl, lab, why, tail))


def third_rows_refusal(rows, third_by):
    """Registry rows of a third judge (module text): None when every row whose "by" starts with THIRD_BY_PREFIX is
    exactly THIRD_BY (None = no third judge in this run: then there must be no such row), else the one-line reason
    (how many rows, the first differing "by"). Used by Run.setup and by sel_third.py (plan / decide / verify)."""
    bad = [r for r in rows if r['by'].startswith(THIRD_BY_PREFIX) and r['by'] != third_by]
    if not bad:
        return None
    if third_by is None:
        return ('third judge rows in the registry but no --third-config: %d rows (first: %r)'
                % (len(bad), bad[0]['by']))
    return ('the registry holds %d rows of a third judge other than this one (first differing by: %r; this third '
            'judge: %r)' % (len(bad), bad[0]['by'], third_by))


def enc(o): return json.dumps(o, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode()
def sha_b(b): return hashlib.sha256(b).hexdigest()
def sha(p): return sha_b(Path(p).read_bytes())
def rel(p): return os.path.relpath(str(p), str(R))
def ids_sha(ids): return sha_b(json.dumps(list(ids), ensure_ascii=False, separators=(',', ':')).encode())
def stamp(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def parse_cell(cell):
    """'x' -> ('x', None, None); 'E_L17_s2.00' -> ('E', 17, 2.0) (spec section 3)."""
    if cell == 'x':
        return 'x', None, None
    m = CELL_RE.match(cell)
    if not m:
        raise SystemExit('bad cell id %r' % cell)
    return m.group(1), int(m.group(2)), float(m.group(3))


def item_of(c): return {'question': c['question'], 'gold': list(c['gold_refs']), 'incorrect': list(c['incorrect'] or []), 'prediction': c['prediction']}


# ---------------------------------------------------------------------------------------------------- engine access
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT)
GROUP_GRACE_S = 10                                       # seconds between TERM and KILL of a child's process group


class Terminated(SystemExit):
    """Raised in the main thread on SIGTERM / SIGINT, so that cleanup (child group, receipt) runs."""


class Refused(SystemExit):
    """A refusal of Run.setup before any work unit is built: exit code 2; str() is the one-line reason (the caller
    prints it to stderr before raising, since an integer exit code prints nothing)."""

    def __init__(self, msg):
        super().__init__(2)
        self.msg = msg

    def __str__(self):
        return self.msg


def _on_stop_signal(signum, frame):
    raise Terminated(128 + signum)


def _unblock_stop_signals():
    """preexec_fn of a child: the parent blocks the stop signals around Popen; the child must not inherit that mask."""
    signal.pthread_sigmask(signal.SIG_UNBLOCK, set(STOP_SIGNALS))


def stop_group(p, grace=GROUP_GRACE_S):
    """Terminate the whole process group of child P (its own session): TERM, wait up to GRACE s, then KILL; reap the
    child; finally KILL whatever is left in the group (grandchildren). Further stop signals are ignored meanwhile."""
    prev = {}
    if threading.current_thread() is threading.main_thread():
        prev = {s: signal.signal(s, signal.SIG_IGN) for s in STOP_SIGNALS}
    try:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            p.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            p.wait()
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    finally:
        for s, h in prev.items():
            signal.signal(s, h)


def run_child(cmd, **kw):
    """subprocess with the child in its own process group; on a stop signal or any exception while it runs, the group is
    stopped and reaped (stop_group) before the exception propagates. Returns the exit code."""
    main = threading.current_thread() is threading.main_thread()
    prev = {s: signal.signal(s, _on_stop_signal) for s in STOP_SIGNALS} if main else {}
    p = None
    try:
        old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set(STOP_SIGNALS))
        try:
            p = subprocess.Popen(cmd, start_new_session=True, preexec_fn=_unblock_stop_signals, **kw)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)      # a pending stop signal is delivered here
        return p.wait()
    except BaseException:
        if p is not None:
            stop_group(p)
        raise
    finally:
        for s, h in prev.items():
            signal.signal(s, h)


class Engine:
    """Subprocess and in-process access to the official judge code (Iteration_01/code), as the copies do it."""

    def __init__(self, config_path, child_env, log):
        self.config_path = Path(config_path)
        self.child_env = child_env
        self.log = log
        sys.path[:0] = [str(ICODE / 'scripts/review_checks'), str(ICODE)]
        import judge_two_axis_run as j
        from core.judge_two_axis_contract import judge_contract, canonical_sha, request_identity
        from core.judge_cache_store import cache_lock, replace_rows_unlocked, record_conflicts_unlocked
        from core.judge import cache_filename
        from core.judge_two_axis import CACHE_PREFIX
        self.j = j
        self.cfg = j.load_cfg(str(self.config_path))
        self.contract = judge_contract('pro', self.cfg)
        self.contract_sha = canonical_sha(self.contract)
        self.request_sha = canonical_sha(request_identity(self.contract))
        self.cache_name = cache_filename(self.cfg['pro']['model'], prefix=CACHE_PREFIX)
        self._store = (cache_lock, replace_rows_unlocked, record_conflicts_unlocked)

    def env(self, cache=None, extra=None):
        e = dict(self.child_env)
        if cache:
            e['TD_JUDGE2_CACHE'] = str(cache)
        e.update(extra or {})
        return e

    def call(self, argv, log, cache=None, extra=None, check=True):
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('a') as f:
            f.write('== %s %s\n' % (stamp(), ' '.join(map(str, argv))))
            f.flush()
            rc = run_child([sys.executable, '-B', *map(str, argv)], cwd=str(ICODE), env=self.env(cache, extra),
                           stdout=f, stderr=subprocess.STDOUT)
        if check and rc != 0:
            raise RuntimeError('%s failed (exit %d), log %s' % (Path(str(argv[0])).name, rc, log))
        return rc

    def cells_of(self, w):
        if not (w / 'judge2/meta.json').is_file():
            self.call([ICODE / 'scripts/review_checks/judge_two_axis_run.py', 'cells', w, '--generation', 'judge_input.json'],
                      w / 'cells.log')
        return self.j._workspace(str(w))[1]

    def request_keys(self, c):
        return self.j.judge_request_keys(c, 'pro', self.cfg)

    def stored_view(self, index, c):
        """Direct cache lookup: reply_view (module text) of cell C from the replies INDEX holds for its two requests,
        with the engine's parsers (parse_truth, parse_info, judge_own_label)."""
        from core.judge_two_axis import parse_truth, parse_info, judge_own_label
        return index_view(index, self.request_keys(c), parse_truth, parse_info, judge_own_label)

    def stored_label(self, index, c):
        """Direct cache lookup (third-judge guard in plan mode): the label of cell C (stored_view; None when the replies
        give none), or 'missing' when a request has no stored reply."""
        v = self.stored_view(index, c)
        return 'missing' if v['missing'] else v['label']

    def write_cache(self, cache_dir, rows, sources):
        """New / extended unit cache: merge semantics of judge2_cache_merge.py (identical rows once, order kept)."""
        cache_lock, replace_rows_unlocked, record_conflicts_unlocked = self._store
        cache_dir.mkdir(parents=True, exist_ok=True)
        out = cache_dir / self.cache_name
        with cache_lock(str(out)):
            old = read_rows_tolerant(out)[0] if out.exists() else []
            keep, seen = [], set()
            for r in old + rows:
                s = json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
                if s in seen:
                    continue
                seen.add(s)
                keep.append(r)
            replace_rows_unlocked(str(out), keep)
            record_conflicts_unlocked(str(out), keep, sources=sources)
        return out


def read_rows_tolerant(path):
    """Rows of a reply cache read WITHOUT its lock (the old caches are read only, no lock file is created next to them);
    a trailing line without newline (an append in flight) is ignored. Returns (rows, sha256 of the bytes used)."""
    data = Path(path).read_bytes()
    cut = data.rfind(b'\n') + 1
    data = data[:cut]
    rows = []
    for ln in data.decode('utf-8').splitlines():
        if ln.strip():
            r = json.loads(ln)
            if not isinstance(r, dict) or not isinstance(r.get('key'), str) or not isinstance(r.get('answer'), str):
                raise ValueError('reply cache row requires string key and answer: %s' % path)
            rows.append(r)
    return rows, sha_b(data)


class SeedIndex:
    """key -> archived reply rows, over every seed cache (read once) plus the rows this run adds."""

    def __init__(self, cache_name, dirs):
        self.rows = collections.OrderedDict()
        self.sigs = set()
        self.sources = []
        for d in dirs:
            p = Path(d) / cache_name
            if not p.is_file():
                continue
            rows, digest = read_rows_tolerant(p)
            self.sources.append({'path': rel(p), 'sha256_read': digest, 'rows': len(rows)})
            self.add(rows)

    def add(self, rows):
        for r in rows:
            s = json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
            if s in self.sigs:
                continue
            self.sigs.add(s)
            self.rows.setdefault(r['key'], []).append(r)

    def rows_for(self, keys):
        return [r for k in sorted(keys) for r in self.rows.get(k, [])]


def expand_dirs(sources, key_list, key_glob):
    out = [R / d for d in sources.get(key_list, [])]
    for g in sources.get(key_glob, []):
        out += [Path(p) for p in sorted(glob.glob(str(R / g), recursive=True))]
    seen, res = set(), []
    for p in out:
        k = os.path.realpath(str(p))
        if k not in seen:
            seen.add(k)
            res.append(p)
    return res


def judge_dir_cache_files(jd, cache_name):
    """Every reply cache file <jd>/cache/**/<cache_name>, sorted: the files sel_third.py reads for a judge (Judge.load)
    and the only files of the third judge's index here (Run.setup); one helper, so the two lists cannot differ."""
    return sorted((Path(jd) / 'cache').glob('**/' + cache_name))


def joint_contract(model, host, rubric_sha256):
    """The joint-audit contract a vote must have been made under: endpoint (model, host) and rubric."""
    return {'model': model, 'host': host, 'rubric_sha256': rubric_sha256}


def _source_mismatch(jc, model, host, rubric_sha256):
    why = []
    if (model, host) != (jc['model'], jc['host']):
        why.append('judge endpoint %s@%s' % (model, host))
    if rubric_sha256 != jc['rubric_sha256']:
        why.append('rubric %s' % str(rubric_sha256)[:16])
    return '; '.join(why)


def load_votes(sources, jc):
    """Union vote file(s) + every joint receipt, ONE merge rule for all of them. Returns (votes, files, stats):
    votes = input sha -> list of candidate entries {status, verdict, request_sha256, source} from sources whose judge
    endpoint and rubric equal the joint contract JC; nothing is decided here (resolve_vote decides). A union vote file
    records its rubric but no model: its producer (joint_audit.py) fixes model and host, and each vote's request_sha256
    (whose body contains the model) is checked at lookup. stats counts rejected sources / votes by reason."""
    v = collections.defaultdict(list)
    files = []
    stats = {'rejected_votes_by_reason': collections.Counter(), 'sources_used': 0, 'sources_rejected': []}

    def take(h, entry, why):
        if why:
            stats['rejected_votes_by_reason'][why] += 1
        else:
            v[h].append(entry)
    for f in sources.get('vote_files', []):
        p = R / f
        doc = json.loads(gzip.open(p).read())
        files.append({'path': f, 'sha256': sha(p)})
        why = _source_mismatch(jc, CONTRACT_MODEL, JOINT_HOST, doc.get('rubric_sha256'))
        if why:
            stats['sources_rejected'].append({'path': f, 'why': why})
        for h, vv in doc['votes'].items():
            take(h, {'status': vv.get('status'), 'verdict': vv.get('verdict'), 'request_sha256': vv.get('request_sha256'),
                     'source': f}, why)
    for d in expand_dirs(sources, 'receipt_dirs', 'receipt_globs'):
        for p in sorted(Path(d).glob('*.receipt.json')):
            files.append({'path': rel(p), 'sha256': sha(p)})
            doc = json.loads(p.read_bytes())
            why = _source_mismatch(jc, doc.get('model'), JOINT_HOST, doc.get('rubric_sha256'))
            if why:
                stats['sources_rejected'].append({'path': rel(p), 'why': why})
            for r in doc['rows']:
                take(r['input_sha256'], {'status': 'scored', 'verdict': r['verdict'],
                                         'request_sha256': r.get('request_sha256'), 'source': rel(p)}, why)
    stats['sources_used'] = len(files) - len(stats['sources_rejected'])
    stats['rejected_votes_by_reason'] = dict(stats['rejected_votes_by_reason'])
    return dict(v), files, stats


def same_verdict(a, b):
    """Two joint verdicts are the same iff the labels are equal and, for U, the allowed label SETS are equal."""
    if not isinstance(a, dict) or not isinstance(b, dict) or a.get('label') != b.get('label'):
        return False
    if a.get('label') == 'U':
        return set(a.get('allowed_labels') or []) == set(b.get('allowed_labels') or [])
    return True


def resolve_vote(entries, request_sha256=None):
    """-> (state, verdict). state: 'none' (no usable vote: the input still needs an audit), 'unscored' (audited, no
    verdict), 'conflict' (different verdicts: unresolved), 'scored' (one verdict). With REQUEST_SHA256, only entries
    recording exactly that request are usable. Independent of the order of ENTRIES."""
    use = [e for e in entries or [] if request_sha256 is None or e.get('request_sha256') == request_sha256]
    if not use:
        return 'none', None
    scored = [e['verdict'] for e in use if e.get('status') == 'scored' and isinstance(e.get('verdict'), dict)]
    if not scored:
        return 'unscored', None
    if all(same_verdict(scored[0], x) for x in scored[1:]):
        return 'scored', scored[0]
    return 'conflict', None


# ---------------------------------------------------------------------------------------------------- judge input
def restrict(src, conds, ids, dst, tag):
    """The judge input with only CONDS (original order) and IDS (original order); as the copies' restrict()."""
    e = json.loads(Path(src).read_bytes())
    if ids is None:
        ids = [r['pair_id'] for r in e['evaluations']]
    allc = e['conditions']
    keep_c = [c for c in allc if c in conds]
    if len(keep_c) != len(conds):
        raise SystemExit('%s: conditions %s not all in %s' % (src, conds, allc))
    want = set(ids)
    rows = []
    for r in e['evaluations']:
        if r['pair_id'] not in want:
            continue
        r = dict(r)
        for k in ('outputs', 'finished', 'rule_abstain'):
            if isinstance(r.get(k), dict):
                r[k] = {c: r[k][c] for c in keep_c}
        rows.append(r)
    if len(rows) != len(want):
        raise SystemExit('%s: %d of %d questions found' % (src, len(rows), len(want)))
    e = dict(e)
    e['conditions'] = keep_c
    e['evaluations'] = rows
    e['question_ids'] = [r['pair_id'] for r in rows]
    if isinstance(e.get('condition_specs'), list):
        e['condition_specs'] = [s for s in e['condition_specs'] if s.get('name') in keep_c]
    e[tag] = {'file': str(src), 'sha256': sha(src), 'conditions': keep_c, 'n': len(rows)}
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if json.loads(dst.read_bytes()) != e:
            raise SystemExit('%s exists and differs' % dst)
    else:
        dst.write_text(json.dumps(e, sort_keys=True, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------------------------------- batches / stop
def judge_in_batches(order, batch_size, judge_ids, should_stop):
    """Judge ORDER in consecutive batches; after each batch ask should_stop(done) (done = id -> item, a prefix).
    Returns (done, status) with status 'complete' or 'stopped'. Never judges past the batch where it stops."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch size must be a positive int')
    done = collections.OrderedDict()
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        res = judge_ids(start, ids)
        if set(res) != set(ids):
            raise RuntimeError('a batch returned other items than asked')
        for q in ids:
            done[q] = res[q]
        if len(done) < len(order) and should_stop(done):
            return done, 'stopped'
    return done, 'complete'


def triv_stop_fn(order, base_items, tol, triv_pair_summary, certain_fail_triv):
    """Rule 7.2 / 7.3 (review reply section 2.2) through sel_rule: item-by-item difference to the baseline over the done prefix
    plus the best the not-yet-judged items can still contribute, for both halves of the line (SPEC9: net and wrong
    count); the cell stops only when both certainly fail."""
    def stop(done):
        s = triv_pair_summary(order, done, base_items)
        return certain_fail_triv(s['diff_low'], s['rest_best'], s['wrong_diff_low'], s['wrong_rest_best'], tol)
    return stop


def item_scores(kind, lab):
    """One item of the record payload from the internal label (answered, score_low, score_high, input)."""
    sub = 1 if lab['sub'] else 0
    inp = lab.get('inp') if sub else None
    if sub and not (isinstance(inp, str) and re.fullmatch(r'[0-9a-f]{64}', inp)):
        raise RuntimeError('an answered item without its judge input sha256')
    return {'answered': sub, 'score_low': lab['lo'], 'score_high': lab['hi'], 'input': inp}


def summarise(items):
    s = collections.Counter()
    for x in items.values():
        if not x['answered']:
            s['not_submitted'] += 1
        elif x['score_low'] == x['score_high'] == 1:
            s['right'] += 1
        elif x['score_low'] == x['score_high'] == -1:
            s['wrong'] += 1
        elif x['score_low'] == x['score_high'] == 0:
            s['other_zero'] += 1
        else:
            s['unresolved'] += 1
    s['n'] = len(items)
    s['answered'] = sum(x['answered'] for x in items.values())
    s['net_low'] = sum(x['score_low'] for x in items.values())
    s['net_high'] = sum(x['score_high'] for x in items.values())
    return dict(s)


# ---------------------------------------------------------------------------------------------------- records
def write_json_atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / ('.%s.tmp.%d' % (path.name, os.getpid()))
    tmp.write_text(json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


def write_record(path, rec):
    """Atomic; never overwrite a finished record (complete or stopped) with different content."""
    if path.exists():
        old = json.loads(path.read_bytes())
        if old.get('status') in ('complete', 'stopped'):
            if old == rec:
                return 'unchanged'
            raise SystemExit('record %s exists (%s) and differs; refusing to overwrite' % (path, old.get('status')))
    write_json_atomic(path, rec)
    return 'written'


def ensure_order(records, model, okind, order):
    """records/<model>/_orders/<okind>.json: written by the first writer, later writers must find it identical."""
    p = Path(records) / model / '_orders' / ('%s.json' % okind)
    if p.exists():
        doc = json.loads(p.read_bytes())
        if doc.get('kind') != okind or doc.get('order') != list(order):
            raise SystemExit('order file %s differs from this batch\'s order' % p)
    else:
        write_json_atomic(p, {'kind': okind, 'order': list(order)})
    return sha(p)


# ---------------------------------------------------------------------------------------------------- the run
class Run:
    def __init__(self, a):
        self.a = a
        self.t0 = stamp()
        self.manifest_path = Path(a.manifest)
        self.m = json.loads(self.manifest_path.read_bytes())
        if self.m.get('schema') != 'sel1203.judge_manifest.v1':
            raise SystemExit('not a sel1203 judge manifest')
        self.batch = self.m['batch']
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', self.batch):
            raise SystemExit('bad batch name')
        self.records = R / self.m['records_dir']
        self.sources = self.m.get('evidence_sources') or DEFAULT_SOURCES
        self.logf = JD / 'logs' / ('%s.log' % self.batch)
        self.logf.parent.mkdir(parents=True, exist_ok=True)
        self.work = JD / 'work' / self.batch
        self.cache_root = JD / 'cache' / self.batch
        self.joint_dir = JD / 'joint' / self.batch
        self.labels_dir = JD / 'labels' / self.batch
        self.meter_dir = JD / 'billing' / self.batch
        self.receipt = JD / 'receipts' / ('%s.json' % self.batch)
        self.counts = collections.Counter()
        self.units = []
        self.cells_out = []
        self.used_reply_models = collections.Counter()
        self.vote_conflicts = set()                   # family inputs of this batch with different verdicts (unresolved)
        self.vote_request_mismatch = set()            # family inputs whose only votes record another request

    def say(self, *msg):
        line = '%s %s %s' % (stamp(), self.batch, ' '.join(str(x) for x in msg))
        print(line, flush=True)
        with self.logf.open('a') as f:
            f.write(line + '\n')

    # ---- setup
    def judge_identity(self):
        """The option checks, the judges' engines and identities (self.judge, self.third_by) and the contract string
        (self.contract_str); reads only the judge configs. The first part of setup; --print-contract stops here."""
        a = self.a
        self.screen = getattr(a, 'screen', 'selection_scope')
        second = getattr(a, 'second_config', None)
        if second is not None:
            # Two judges (module text): only in the cache-reading modes of the --config path, without the joint audit.
            if not getattr(a, 'config', None) or not a.new_contract or self.screen != 'none' or not a.cache_only:
                raise SystemExit('--second-config is only accepted together with --config, --new-contract, --screen none '
                                 'and --plan or --cache-only')
            cfg2_path = Path(second).resolve()
            cfg2 = json.loads(cfg2_path.read_bytes())
            first = json.loads(Path(a.config).resolve().read_bytes())
            model2, base_url2 = cfg2['pro']['model'], cfg2['pro']['base_url']
            if model2 == first['pro']['model']:
                # the reply cache file name depends on the model only: the same model (even behind another base_url)
                # would read the first judge's replies as its own
                raise SystemExit('--second-config names the same judge model as --config (%s); two judges must differ'
                                 % (model2,))
            key_env2 = cfg2['pro'].get('api_key_env', 'DEEPSEEK_API_KEY')
            if not re.fullmatch(r'[A-Z][A-Z0-9_]*', key_env2):
                raise SystemExit('bad api_key_env in the second judge config')
        third = getattr(a, 'third_config', None)
        if third is not None:
            # Third judge (module text): only its identity, the contract string and the guard; scores are unchanged.
            if second is None:
                raise SystemExit('--third-config is only accepted together with --second-config')
            cfg3_path = Path(third).resolve()
            cfg3 = json.loads(cfg3_path.read_bytes())
            model3, base_url3 = cfg3['pro']['model'], cfg3['pro']['base_url']
            if model3 in (first['pro']['model'], model2):
                raise SystemExit('--third-config names the judge model of --config or --second-config (%s); the three '
                                 'judges must differ' % (model3,))
            key_env3 = cfg3['pro'].get('api_key_env', 'DEEPSEEK_API_KEY')
            if not re.fullmatch(r'[A-Z][A-Z0-9_]*', key_env3):
                raise SystemExit('bad api_key_env in the third judge config')
        if getattr(a, 'config', None):
            # Another judge, described completely by its own config file (model, endpoint and request fields of the
            # "pro" slot). It is a new contract by construction. Its requests are not sent from here: the engine sends
            # plain (non-streaming) requests, so sel_judge_fill.py fills the reply cache and this program reads it.
            if a.model or a.base_url:
                raise SystemExit('--config already names the judge; do not combine it with --model / --base-url')
            if not a.new_contract:
                raise SystemExit('--config names a judge other than the archived contract (%s @ %s): no archived '
                                 'judgment is reused; add --new-contract to accept' % (CONTRACT_MODEL, CONTRACT_BASE_URL))
            if not a.cache_only:
                raise SystemExit('with --config only --plan and --cache-only are supported; send the missing requests '
                                 'with sel_judge_fill.py first')
            cfg_path = Path(a.config).resolve()
            base_cfg = json.loads(cfg_path.read_bytes())
            model, base_url = base_cfg['pro']['model'], base_cfg['pro']['base_url']
            self.override = True
        else:
            model = a.model or CONTRACT_MODEL
            base_url = a.base_url or CONTRACT_BASE_URL
            self.override = (model, base_url) != (CONTRACT_MODEL, CONTRACT_BASE_URL)
            if self.override and not a.new_contract:
                raise SystemExit('--model / --base-url differ from the contract (%s @ %s): the cache identity includes both, so '
                                 'no archived judgment would be reused and the contract changes; add --new-contract to accept'
                                 % (CONTRACT_MODEL, CONTRACT_BASE_URL))
            base_cfg = json.loads(DEFAULT_CONFIG.read_bytes())
            if (base_cfg['pro']['model'], base_cfg['pro']['base_url']) != (CONTRACT_MODEL, CONTRACT_BASE_URL):
                raise SystemExit('two_axis_v6.json no longer names the contracted judge; stop')
            cfg_path = DEFAULT_CONFIG
            if self.override:
                base_cfg['pro']['model'] = model
                base_cfg['pro']['base_url'] = base_url
                cfg_path = JD / 'configs' / ('%s.json' % self.batch)
                write_json_atomic(cfg_path, base_cfg)
        key_env = base_cfg['pro'].get('api_key_env', 'DEEPSEEK_API_KEY')   # the engine reads <key_env> or <key_env>_FILE
        if not re.fullmatch(r'[A-Z][A-Z0-9_]*', key_env):
            raise SystemExit('bad api_key_env in the judge config')
        host = re.sub(r'^[a-z]+://', '', base_url).split('/')[0]
        env = {k: v for k, v in os.environ.items() if k not in ('DEEPSEEK_API_KEY', 'DEEPSEEK_API_KEY_FILE', 'OPENAI_BASE_URL',
                                                                key_env, key_env + '_FILE')}
        env.update({'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': str(ICODE),
                    'PYTHONUNBUFFERED': '1', 'TD_DATA_DIR': str(R / 'code/data/processed'),
                    'SEL_METER_DIR': str(self.meter_dir), 'SEL_OFFPEAK': '1' if a.offpeak else '0',
                    'SEL_JUDGE_MODEL': model, 'SEL_JUDGE_HOST': host})
        if self.override:
            env['TD_JUDGE2_CONFIG'] = str(cfg_path)
        if a.cache_only:
            env['SEL_NO_PAY'] = '1'
            env[key_env] = PLACEHOLDER_KEY                  # lets the client be built; the meter refuses every wire call
            if a.key_file:
                env[key_env + '_FILE'] = str(a.key_file)
        else:
            if not a.key_file or a.cap_cny is None:
                raise SystemExit('a paid run needs --key-file and --cap-cny (or use --cache-only)')
            if a.cap_cny <= 0:
                raise SystemExit('--cap-cny must be positive')
            env['SEL_NO_PAY'] = '0'
            env['SEL_METER_CAP'] = repr(float(a.cap_cny))
            env[key_env + '_FILE'] = str(a.key_file)
        if self.screen not in ('selection_scope', 'none'):
            raise SystemExit('--screen must be selection_scope or none')
        self.judge = {'model': model, 'base_url': base_url, 'host': host, 'config': rel(cfg_path),
                      'joint_audit_endpoint': ('%s @ %s (fixed in joint_audit.py)' % (CONTRACT_MODEL, CONTRACT_BASE_URL)
                                               if self.screen == 'selection_scope' else 'not used (family screen none)'),
                      'family_screen': self.screen, 'config_sha256': sha(cfg_path), 'override': self.override}
        self.E = Engine(cfg_path, env, self.logf)
        self.judge.update(contract_sha256=self.E.contract_sha, request_sha256=self.E.request_sha)
        self.E2 = None
        if second is not None:
            host2 = re.sub(r'^[a-z]+://', '', base_url2).split('/')[0]
            env2 = {k: v for k, v in env.items() if k not in (key_env2, key_env2 + '_FILE')}
            env2.update({'TD_JUDGE2_CONFIG': str(cfg2_path), 'SEL_JUDGE_MODEL': model2, 'SEL_JUDGE_HOST': host2,
                         key_env2: PLACEHOLDER_KEY})            # cache-only: no key file for the second judge
            self.E2 = Engine(cfg2_path, env2, self.logf)
            self.judge['second'] = {'model': model2, 'base_url': base_url2, 'host': host2, 'config': rel(cfg2_path),
                                    'config_sha256': sha(cfg2_path), 'contract_sha256': self.E2.contract_sha,
                                    'request_sha256': self.E2.request_sha}
            self.contract_str = ('qa_two_axis_v6 two judges: pro %s@%s contract %s request %s + pro %s@%s contract %s '
                                 'request %s; agree on the score, otherwise human verdict or unresolved; family screen none'
                                 % (model, host, self.E.contract_sha[:16], self.E.request_sha[:16], model2, host2,
                                    self.E2.contract_sha[:16], self.E2.request_sha[:16]))
            if third is not None:
                import sel_third
                host3 = re.sub(r'^[a-z]+://', '', base_url3).split('/')[0]
                env3 = {k: v for k, v in env.items() if k not in (key_env3, key_env3 + '_FILE')}
                env3.update({'TD_JUDGE2_CONFIG': str(cfg3_path), 'SEL_JUDGE_MODEL': model3, 'SEL_JUDGE_HOST': host3,
                             key_env3: PLACEHOLDER_KEY})        # never called: only its request keys are computed
                self.E3 = Engine(cfg3_path, env3, self.logf)
                self.judge['third'] = {'model': model3, 'base_url': base_url3, 'host': host3, 'config': rel(cfg3_path),
                                       'config_sha256': sha(cfg3_path), 'contract_sha256': self.E3.contract_sha,
                                       'request_sha256': self.E3.request_sha, 'rule': sel_third.THIRD_RULE}
                self.third_by = sel_third.third_by(model3, host3, self.E3.contract_sha, self.E3.request_sha,
                                                   sel_third.THIRD_RULE)
                # SPEC10 wording (module text): the decision is computed from the current replies, a person overrides
                self.contract_str = ('qa_two_axis_v6 two judges: pro %s@%s contract %s request %s + pro %s@%s contract %s '
                                     'request %s; agree on the score, otherwise a person\'s verdict, else the decision on '
                                     'the current replies of the third judge (%s), else unresolved; family screen none'
                                     % (model, host, self.E.contract_sha[:16], self.E.request_sha[:16], model2, host2,
                                        self.E2.contract_sha[:16], self.E2.request_sha[:16], self.third_by))
        elif self.screen == 'none':
            # Every submitted answer is judged by the two questions; no joint audit, no joint vote is read or used.
            self.contract_str = ('qa_two_axis_v6 pro %s@%s contract %s request %s; family screen none'
                                 % (model, host, self.E.contract_sha[:16], self.E.request_sha[:16]))
        else:
            self.contract_str = ('qa_two_axis_v6 pro %s@%s contract %s request %s; joint_answer_audit_v1 rubric %s; '
                                 'family screen selection_scope' % (model, host, self.E.contract_sha[:16],
                                                                    self.E.request_sha[:16], sha(JA / 'rubric.txt')[:16]))
        return self.contract_str

    def setup(self):
        a = self.a
        self.judge_identity()
        model, host = self.judge['model'], self.judge['host']
        self.say('setup', 'mode', 'cache-only' if a.cache_only else 'paid', 'judge', model, host, 'offpeak', a.offpeak,
                 'batch-size', a.batch_size, 'key file given', bool(a.key_file), 'output root', rel(JD),
                 'records', rel(self.records))
        if self.E2 is not None:
            self.say('second judge', self.judge['second']['model'], self.judge['second']['host'], 'config',
                     self.judge['second']['config'])
        if getattr(self, 'E3', None) is not None:
            self.say('third judge', self.judge['third']['model'], self.judge['third']['host'], 'config',
                     self.judge['third']['config'], 'rule', self.judge['third']['rule'])
        import sel_human
        self.human, human_conflicts, self.human_info = sel_human.load(sel_human.registry_path(JD))
        self.human_applied = set()
        reg_rows = sel_human.read_rows(sel_human.registry_path(JD))
        if getattr(self, 'E3', None) is not None:
            # every input with a registry row (any label, any author) and the kind of its author (third judge / person)
            kinds = collections.defaultdict(set)
            for r in reg_rows:
                kinds[r['input']].add('third judge' if r['by'].startswith(THIRD_BY_PREFIX) else 'person')
            self.human_known = set(kinds)
            self.human_kind = {h: ('third judge' if k == {'third judge'} else 'person') for h, k in kinds.items()}
            # SPEC10: the rows of this third judge are audit records (checked against the recomputed decision)
            self.machine = machine_rows(reg_rows, self.third_by)
            self.third_stale, self.third_applied, self.third_rows_checked = {}, set(), set()
            self.say('third judge rows', sum(len(v) for v in self.machine.values()), 'for', len(self.machine),
                     'inputs (audit records: every one is checked against the decision on the current replies)')
        self.say('human verdicts', len(self.human), 'inputs with one label;', len(human_conflicts),
                 'with conflicting rows (not used)')
        # registry rows of a third judge (module text): only this run's third judge, none without --third-config
        why = third_rows_refusal(reg_rows, getattr(self, 'third_by', None))     # third_by is set only with E3
        if why:
            why = 'refused: %s; the whole registry %s was checked; no work unit was built' % (
                why, rel(sel_human.registry_path(JD)))
            print('sel_judge: %s' % why, file=sys.stderr, flush=True)
            raise Refused(why)
        t = time.time()
        seed_dirs = expand_dirs(self.sources, 'seed_caches', 'seed_cache_globs')
        self.index = SeedIndex(self.E.cache_name, seed_dirs)
        self.say('seed index', len(self.index.rows), 'keys from', len(self.index.sources), 'caches in %.0f s' % (time.time() - t))
        if self.E2 is not None:
            t = time.time()
            self.index2 = SeedIndex(self.E2.cache_name, seed_dirs)      # the second judge's cache file name, same dirs
            self.say('seed index (second judge)', len(self.index2.rows), 'keys from', len(self.index2.sources),
                     'caches in %.0f s' % (time.time() - t))
        if getattr(self, 'E3', None) is not None:
            t = time.time()
            # the third judge's replies: exactly the files sel_third.py reads, never the seed dirs (module text)
            files3 = judge_dir_cache_files(JD, self.E3.cache_name)
            self.index3 = SeedIndex(self.E3.cache_name, [p.parent for p in files3])
            self.say('seed index (third judge)', len(self.index3.rows), 'keys from', len(self.index3.sources),
                     'caches read from %s/**/%s (the files sel_third.py reads; not the seed dirs) in %.0f s'
                     % (rel(JD / 'cache'), self.E3.cache_name, time.time() - t))
        if self.screen == 'none':
            self.jc, self.votes, self.vote_files = None, {}, []
            self.vote_stats = {'rejected_votes_by_reason': {}, 'note': 'family screen none: no joint vote is read'}
            self.say('votes', 'none read (family screen none)')
        else:
            self.jc = joint_contract(model, host, sha(JA / 'rubric.txt'))
            self.votes, self.vote_files, self.vote_stats = load_votes(self.sources, self.jc)
            self.say('votes', len(self.votes), 'inputs usable; rejected', json.dumps(self.vote_stats['rejected_votes_by_reason'],
                                                                                  sort_keys=True))

    def jreq(self, it):
        """request_sha256 the current joint contract gives this exact input: joint_audit.request (GPT's code, imported
        read-only) on the current rubric, hashed as joint_audit.py hashes it. Under --new-contract no archived vote
        matches anyway (the endpoint check rejects them all)."""
        if getattr(self, '_ja', None) is None:
            spec = importlib.util.spec_from_file_location('sel_judge_joint_audit', str(JA / 'joint_audit.py'))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._ja = (mod, (JA / 'rubric.txt').read_text())
        mod, rubric = self._ja
        return mod.digest(mod.encode(mod.request(it, rubric)))

    def vote_state(self, h, request_sha256):
        """resolve_vote on the usable votes of input H; votes recording another request are counted, not used."""
        ents = self.votes.get(h) or []
        if ents and not any(e.get('request_sha256') == request_sha256 for e in ents):
            self.vote_request_mismatch.add(h)
        return resolve_vote(ents, request_sha256)

    def person_row(self, h):
        """True when input H has a row of a person in the registry (setup: human_kind; module text)."""
        return (getattr(self, 'human_kind', None) or {}).get(h) == 'person'

    def third_pass(self, acells, pre, inp, labels_of):
        """The third judge over the cells of ACELLS (module text, SPEC10). Only cells on which the first two judges do
        not agree and whose input has no row of a person; labels_of(c) -> (x, y), or None to skip the cell (plan: a
        first / second reply is missing). Per such cell: the third judge's request keys without a stored reply (third
        seed index) are counted; with both replies stored the decision is recomputed, third_decision(x, y, z) with z =
        Engine.stored_view's label, and a row of this third judge for its input is compared with it.
        -> (missing keys, {item id: (decision label or None, why)}, {input: stale entry} (stale_third))."""
        import sel_third
        miss, dec, by_input = 0, {}, {}
        for c in acells:
            xy = labels_of(c)
            if xy is None or combine_two(xy[0], xy[1], None)[3] == 'agree':
                continue
            q = c['pair_id'][len(pre):]
            if self.person_row(inp[q]):
                continue
            m = sum(1 for k in self.E3.request_keys(c) if k not in self.index3.rows)
            if m:
                miss += m                                  # required (a row of the third judge does not exempt)
                continue
            z = self.E3.stored_view(self.index3, c)
            dec[q] = sel_third.third_decision(xy[0], xy[1], z['label'], sel_third.THIRD_RULE)
            by_input[inp[q]] = dec[q]
        machine = getattr(self, 'machine', None) or {}
        stale = stale_third(machine, by_input)
        if getattr(self, 'third_rows_checked', None) is None:
            self.third_rows_checked = set()
        self.third_rows_checked.update(h for h in by_input if h in machine and h not in stale)
        return miss, dec, stale

    def refuse_stale_third(self, stale, tail):
        """Refused (exit 2) with the one line of stale_third_refusal, printed on stderr first."""
        import sel_human
        line = stale_third_refusal(stale, rel(sel_human.registry_path(JD)), tail)
        print('sel_judge: %s' % line, file=sys.stderr, flush=True)
        raise Refused(line)

    # ---- one work unit (one batch of ids from one source file)
    def unit(self, ent, src_i, start, ids):
        src = ent['sources'][src_i]
        cond = src['condition']
        name = 'u%05d_%05d_s%d' % (start, start + len(ids), src_i)     # items [start, end) of the order, source i
        w = self.work / ent['model'] / ent['cell'] / ent['kind'] / name
        cache_dir = self.cache_root / ent['model'] / ent['cell'] / ent['kind'] / name
        tag = 'sel_judge_restricted_from'
        full = w / 'full'
        pre = src.get('id_prefix', '')                  # judge pair id = prefix + record item id (see sel_judge_export)
        restrict(R / src['judge_input'], [cond], [pre + q for q in ids], full / 'judge_input.json', tag)
        cs = self.E.cells_of(full)
        if len(cs) != len(ids):
            raise RuntimeError('cells %d != ids %d' % (len(cs), len(ids)))
        per, fam, axis, jointnew, inp = {}, {}, [], {}, {}
        for c in cs:
            q = c['pair_id'][len(pre):]
            if c['rule_abstain'] or not c['prediction'].strip():
                per[q] = 'not_submitted'
                continue
            it = item_of(c)
            inp[q] = sha_b(enc(it))                     # the record's "input" (schema v2) = the joint lookup key
            sc = selection_scope(c['prediction']) if getattr(self, 'screen', 'selection_scope') == 'selection_scope' else None
            if sc in ('literal_none', 'generic_negative'):
                h = inp[q]
                fam[q] = {'sha': h, 'scope': sc, 'request': self.jreq(it)}
                per[q] = 'family'
                if self.vote_state(h, fam[q]['request'])[0] == 'none':
                    jointnew[h] = it
            else:
                per[q] = 'axis'
                axis.append(q)
        need = set()
        sub = w / 'axis'
        E2 = getattr(self, 'E2', None)                  # the second judge (two-judge mode) or None
        need2 = set()
        sub2 = w / 'axis2'
        E3 = getattr(self, 'E3', None) if E2 is not None else None     # the third judge (guard only) or None
        acells = []                                                    # the judged cells of the axis workspace
        if axis:
            restrict(full / 'judge_input.json', [cond], [pre + q for q in axis], sub / 'judge_input.json', tag)
            for c in self.E.cells_of(sub):
                if not c['prediction'].strip() or c['gold_is_abstention']:
                    continue
                need |= set(self.E.request_keys(c))
                acells.append(c)
            if E2 is not None:
                restrict(full / 'judge_input.json', [cond], [pre + q for q in axis], sub2 / 'judge_input.json', tag)
                for c in E2.cells_of(sub2):
                    if not c['prediction'].strip() or c['gold_is_abstention']:
                        continue
                    need2 |= set(E2.request_keys(c))
        rows = self.index.rows_for(need)
        cpath = self.E.write_cache(cache_dir, rows, [s['path'] for s in self.index.sources])
        have = {r['key'] for r in read_rows_tolerant(cpath)[0]}
        missing = sorted(need - have)
        for r in rows:
            self.used_reply_models[r.get('resolved_model') or r.get('model') or '?'] += 1
        missing2 = []
        if E2 is not None:
            cache_dir2 = cache_dir.parent / (cache_dir.name + '__j2')     # the second judge's own unit cache
            rows2 = self.index2.rows_for(need2)
            cpath2 = E2.write_cache(cache_dir2, rows2, [s['path'] for s in self.index2.sources])
            have2 = {r['key'] for r in read_rows_tolerant(cpath2)[0]}
            missing2 = sorted(need2 - have2)
            for r in rows2:
                self.used_reply_models[r.get('resolved_model') or r.get('model') or '?'] += 1
        u = {'unit': rel(w), 'n': len(ids), 'classes': dict(collections.Counter(per.values())), 'axis_keys': len(need),
             'missing_keys': len(missing), 'joint_new_inputs': len(jointnew)}
        self.counts['axis_keys'] += len(need)
        self.counts['missing_keys'] += len(missing)
        self.counts['joint_new_inputs'] += len(jointnew)
        if E2 is not None:
            u.update(axis_keys_second=len(need2), missing_keys_second=len(missing2))
            self.counts['axis_keys_second'] += len(need2)
            self.counts['missing_keys_second'] += len(missing2)
        if E3 is not None and getattr(self.a, 'plan', False):
            # plan: the first two labels by direct cache lookup; items with a missing first / second reply not counted
            def plan_labels(c):
                x, y = self.E.stored_label(self.index, c), E2.stored_label(self.index2, c)
                return None if 'missing' in (x, y) else (x, y)
            missing3, _, stale3 = self.third_pass(acells, pre, inp, plan_labels)
            u['missing_keys_third'] = missing3
            self.counts['missing_keys_third'] += missing3
            if stale3:                                  # SPEC10: collected here; Run.main / sel_final_judge refuse
                u['third_rows_stale'] = len(stale3)
                if getattr(self, 'third_stale', None) is None:
                    self.third_stale = {}
                self.third_stale.update(stale3)
        if getattr(self.a, 'plan', False):
            self.say('plan', ent['model'], ent['cell'], ent['kind'], name, 'keys', len(need), 'missing', len(missing),
                     'joint new', len(jointnew), *(('second judge keys', len(need2), 'missing', len(missing2))
                                                   if E2 is not None else ()),
                     *(('third judge keys missing', u['missing_keys_third']) if E3 is not None else ()))
            self.units.append(u)
            return {q: {'sub': per[q] != 'not_submitted', 'lo': 0, 'hi': 0, 'lab': 'plan', 'inp': inp.get(q)} for q in ids}
        if self.a.cache_only and (missing or jointnew) and E2 is None:
            raise SystemExit('cache-only: %s needs %d new two-axis requests and %d new joint inputs; nothing was sent'
                             % (name, len(missing), len(jointnew)))
        if self.a.cache_only and (missing or missing2 or jointnew) and E2 is not None:
            jd = getattr(self, 'judge', None) or {}
            raise SystemExit('cache-only: %s needs %d new two-axis requests of the first judge (%s) and %d of the second '
                             'judge (%s), %d new joint inputs; nothing was sent'
                             % (name, len(missing), jd.get('model'), len(missing2), (jd.get('second') or {}).get('model'),
                                len(jointnew)))
        if axis:
            self.paid_step('llm', missing, lambda: self.E.call([METER, 'llm', sub], sub / 'llm.log', cache_dir, check=False))
            hits = self.llm_summary(sub / 'llm.log')
            u['llm'] = hits
            self.counts['llm_api_calls'] += hits.get('api_calls', 0)
            self.counts['llm_cache_hits'] += hits.get('cache_hits', 0)
            self.index.add(read_rows_tolerant(cpath)[0])
        if jointnew:
            self.run_joint(ent, name, jointnew)
        lab = {}
        if axis:
            self.E.call([ICODE / 'scripts/review_checks/judge_two_axis_run.py', 'single', sub, '--judge', 'pro'],
                        sub / 'single.log', cache_dir)
            _, cells, v = self.E.j.load_verified_single(str(sub), 'pro', generation_path=str(sub / 'judge_input.json'),
                                                         require_complete=False)
            for k, c in cells.items():
                if c['condition'] == cond:
                    lab[c['pair_id'][len(pre):]] = v[k]['label'] if v[k]['status'] == 'scored' else None
        lab2 = {}
        if axis and E2 is not None:
            # the same steps for the second judge, in its own sub workspace and unit cache
            self.paid_step('llm', missing2, lambda: E2.call([METER, 'llm', sub2], sub2 / 'llm.log', cache_dir2, check=False))
            hits2 = self.llm_summary(sub2 / 'llm.log')
            u['llm_second'] = hits2
            self.counts['llm_api_calls_second'] += hits2.get('api_calls', 0)
            self.counts['llm_cache_hits_second'] += hits2.get('cache_hits', 0)
            self.index2.add(read_rows_tolerant(cpath2)[0])
            E2.call([ICODE / 'scripts/review_checks/judge_two_axis_run.py', 'single', sub2, '--judge', 'pro'],
                    sub2 / 'single.log', cache_dir2)
            _, cells2, v2 = E2.j.load_verified_single(str(sub2), 'pro', generation_path=str(sub2 / 'judge_input.json'),
                                                      require_complete=False)
            for k, c in cells2.items():
                if c['condition'] == cond:
                    lab2[c['pair_id'][len(pre):]] = v2[k]['label'] if v2[k]['status'] == 'scored' else None
        dec3 = {}
        if E3 is not None:
            # module text (SPEC10): not agreed, no row of a person -> both third-judge requests must have a stored reply;
            # the decision is recomputed from the current labels; a row of this third judge must equal it
            q_of = lambda c: c['pair_id'][len(pre):]                      # noqa: E731
            missing3, dec3, stale3 = self.third_pass(acells, pre, inp, lambda c: (lab.get(q_of(c)), lab2.get(q_of(c))))
            u['missing_keys_third'] = missing3
            self.counts['missing_keys_third'] += missing3
            if missing3 and self.a.cache_only:
                raise SystemExit('cache-only: %s: %d requests of the third judge (%s) are missing for answers on which the '
                                 'first two judges do not agree and that have no row of a person; run sel_third.py (plan, '
                                 'the sender with --only-inputs, decide) first; the record of this cell is not written'
                                 % (name, missing3, self.judge['third']['model']))
            if stale3:
                self.refuse_stale_third(stale3, 'the record of this cell is not written')
        out = {}
        whys = {}
        for q in ids:
            kind = per[q]
            if kind == 'not_submitted':
                out[q] = {'sub': False, 'lo': 0, 'hi': 0, 'lab': '-'}
            elif kind == 'axis' and E3 is not None:
                pr = self.person_row(inp[q])
                lo, hi, lb, why = combine_three(lab.get(q), lab2.get(q), pr,
                                                getattr(self, 'human', {}).get(inp[q]) if pr else None, dec3.get(q))
                out[q] = {'sub': True, 'lo': lo, 'hi': hi, 'lab': lb}
                whys[q] = why
                if why == 'human' and getattr(self, 'human_applied', None) is not None:
                    self.human_applied.add(inp[q])
                if why == 'third':
                    if getattr(self, 'third_applied', None) is None:
                        self.third_applied = set()
                    self.third_applied.add(inp[q])
            elif kind == 'axis' and E2 is not None:
                lo, hi, lb, why = combine_two(lab.get(q), lab2.get(q), getattr(self, 'human', {}).get(inp[q]))
                out[q] = {'sub': True, 'lo': lo, 'hi': hi, 'lab': lb}
                whys[q] = why
                if why == 'human' and getattr(self, 'human_applied', None) is not None:
                    self.human_applied.add(inp[q])
            elif kind == 'axis':
                x = lab.get(q)
                hx = getattr(self, 'human', {}).get(inp[q]) if x is None else None
                if hx is not None:
                    # the judge gave no label for this input and the registry holds one human label for it
                    out[q] = {'sub': True, 'lo': PTS[hx], 'hi': PTS[hx], 'lab': 'M' + hx}
                    if getattr(self, 'human_applied', None) is not None:
                        self.human_applied.add(inp[q])
                else:
                    out[q] = {'sub': True, 'lo': -1, 'hi': 1, 'lab': '?'} if x is None else {'sub': True, 'lo': PTS[x], 'hi': PTS[x], 'lab': x}
            else:
                st, vd = self.vote_state(fam[q]['sha'], fam[q]['request'])
                if st == 'conflict':
                    self.vote_conflicts.add(fam[q]['sha'])
                    out[q] = {'sub': True, 'lo': -1, 'hi': 1, 'lab': 'J!'}       # different verdicts: unresolved
                elif st != 'scored':
                    out[q] = {'sub': True, 'lo': -1, 'hi': 1, 'lab': 'J?'}
                else:
                    al = vd['allowed_labels'] if vd['label'] == 'U' else [vd['label']]
                    p = [PTS[x] for x in al]
                    out[q] = {'sub': True, 'lo': min(p), 'hi': max(p),
                              'lab': 'J' + vd['label'] + ('' if vd['label'] != 'U' else '/' + ''.join(al))}
            if out[q]['sub']:
                out[q]['inp'] = inp[q]
        u['labels'] = dict(collections.Counter(x['lab'] for x in out.values()))
        if E2 is not None:
            u['why'] = dict(collections.Counter(whys.values()))         # combination of the two judges, per item
            if getattr(self, 'why_counts', None) is None:
                self.why_counts = collections.Counter()
            self.why_counts.update(whys.values())
            (w / 'unit.json').write_text(json.dumps(dict(u, family=fam, per=per, why_items=whys), sort_keys=True, indent=1))
        else:
            (w / 'unit.json').write_text(json.dumps(dict(u, family=fam, per=per), sort_keys=True, indent=1))
        self.units.append(u)
        self.say('unit', ent['model'], ent['cell'], ent['kind'], name, json.dumps(u['classes'], sort_keys=True),
                 'keys', len(need), 'missing', len(missing), 'joint new', len(jointnew))
        return out

    @staticmethod
    def llm_summary(log):
        """The JSON summary judge_two_axis_run.py llm prints last (api_calls, cache_hits)."""
        txt = log.read_text()
        i = txt.rfind('\n{\n')
        if i < 0:
            return {}
        try:
            return json.loads(txt[i + 1:].strip())
        except ValueError:
            return {}

    def peak(self):
        """Start rule of the copies' chain: no paid step starts in [08:20, 12:00) or [13:50, 18:00) on weekdays."""
        t = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
        hm = t.hour * 100 + t.minute
        return t.weekday() < 5 and (820 <= hm < 1200 or 1350 <= hm < 1800)

    def wait_offpeak(self):
        if not self.a.offpeak:
            return
        if self.peak():
            self.say('peak window: waiting')
        while self.peak():
            time.sleep(60)

    def paid_step(self, what, missing, fn):
        """Run FN (an official pass through the meter). Window refusals (exit 3) wait for off-peak and resume (the pass is
        resumable, every paid reply is cached); any other failure stops the batch."""
        if missing:
            self.wait_offpeak()
        for attempt in range(1, 9):
            rc = fn()
            if rc == 0:
                return
            if rc == 3 and self.a.offpeak:
                self.say(what, 'refused by the window (try %d); waiting' % attempt)
                time.sleep(60)
                self.wait_offpeak()
                continue
            raise RuntimeError('%s pass failed with exit %d (3 window, 4 cap / balance guard, 5 cache-only refusal)' % (what, rc))
        raise RuntimeError('%s pass: window refusals 8 times' % what)

    def run_joint(self, ent, name, jointnew):
        if self.override:
            raise SystemExit('new joint inputs, but joint_audit.py only calls %s @ %s; refusing under --model/--base-url'
                             % (CONTRACT_MODEL, CONTRACT_BASE_URL))
        stem = re.sub(r'[^A-Za-z0-9_.-]', '_', '%s__%s__%s__%s' % (ent['model'], ent['cell'], ent['kind'], name))
        pk = self.joint_dir / 'packets' / ('%s.json' % stem)
        packet = [jointnew[h] for h in sorted(jointnew)]
        pk.parent.mkdir(parents=True, exist_ok=True)
        if pk.exists() and json.loads(pk.read_bytes()) != packet:
            raise SystemExit('joint packet %s exists and differs' % pk)
        if not pk.exists():
            pk.write_text(json.dumps(packet, ensure_ascii=False, indent=1))

        def go():
            if not self.peak() or not self.a.offpeak:
                return self.E.call([JA / 'joint_audit.py', pk, self.joint_dir, '--meter', METER],
                                   self.joint_dir / ('%s.log' % stem), check=False)
            return 3
        self.paid_step('joint', packet, go)
        self.votes, self.vote_files, self.vote_stats = load_votes(self.sources, self.jc)
        miss = [h for h, it in jointnew.items() if self.vote_state(h, self.jreq(it))[0] == 'none']
        if miss:
            raise RuntimeError('joint audit finished but %d inputs have no vote' % len(miss))

    # ---- one cell
    def cell(self, ent):
        model, cell, kind = ent['model'], ent['cell'], ent['kind']
        direction, layer, strength = parse_cell(cell)
        rkind = {'tune': 'tune_scores', 'triv': 'triv_scores'}[kind]
        order = ent['order']
        if ids_sha(order) != ent['order_ids_sha256']:
            raise SystemExit('manifest order hash mismatch for %s %s %s' % (model, cell, kind))
        for s in ent['sources']:
            if sha(R / s['judge_input']) != s['sha256']:
                raise SystemExit('judge input changed since export: %s' % s['judge_input'])
        osha = ensure_order(self.records, model, kind, order)
        src_of = {}
        for i, s in enumerate(ent['sources']):
            for q in s['ids']:
                if q in src_of:
                    raise SystemExit('item %s in two sources' % q)
                src_of[q] = i
        if set(src_of) != set(order):
            raise SystemExit('sources do not cover the order exactly')

        def judge_ids(start, ids):
            res = {}
            for i in sorted({src_of[q] for q in ids}):
                part = [q for q in ids if src_of[q] == i]
                for q, lab in self.unit(ent, i, start, part).items():
                    res[q] = lab
            return res
        labs = {}

        def judge_scored(start, ids):
            got = judge_ids(start, ids)
            labs.update(got)
            return {q: item_scores(kind, got[q]) for q in ids}

        stop = (lambda done: False)
        base_info = None
        if self.needs_baseline(ent) and not getattr(self.a, 'plan', False):
            why = self.baseline_problem(ent, osha)
            if why:
                raise SystemExit('%s %s %s: baseline refused before any request: %s' % (model, cell, kind, why))
            bp = self.records / model / 'x' / ('%s.json' % rkind)
            b = json.loads(bp.read_bytes())
            net_high_base = sum(x['score_high'] for x in b['items'].values())
            base_info = {'record': rel(bp), 'record_sha256': sha(bp), 'net_high_base': net_high_base}
            if kind == 'triv':
                from sel_rule import triv_pair_summary, certain_fail_triv, tolerance
                tol = tolerance(len(order))
                if not getattr(self.a, 'full', False):      # --full: every item of every cell is judged, no stopped record
                    stop = triv_stop_fn(order, b['items'], tol, triv_pair_summary, certain_fail_triv)
                base_info['tolerance'] = tol
        bs = self.a.batch_size if kind == 'triv' else len(order)
        if getattr(self.a, 'plan', False):
            before = dict(self.counts)
            judge_in_batches(order, len(order), judge_scored, lambda done: False)
            self.cells_out.append({'model': model, 'cell': cell, 'kind': rkind,
                                   'missing_keys': self.counts['missing_keys'] - before.get('missing_keys', 0),
                                   'joint_new_inputs': self.counts['joint_new_inputs'] - before.get('joint_new_inputs', 0),
                                   'axis_keys': self.counts['axis_keys'] - before.get('axis_keys', 0)})
            if getattr(self, 'E2', None) is not None:
                self.cells_out[-1].update(
                    missing_keys_second=self.counts['missing_keys_second'] - before.get('missing_keys_second', 0),
                    axis_keys_second=self.counts['axis_keys_second'] - before.get('axis_keys_second', 0))
                if getattr(self, 'E3', None) is not None:
                    self.cells_out[-1]['missing_keys_third'] = (self.counts['missing_keys_third']
                                                                - before.get('missing_keys_third', 0))
            return
        de = (ent.get('identity') or {}).get('direction_evidence', 'absent')
        if de not in ((None,) if cell == 'x' else ('sha', 'gap')):
            raise SystemExit('%s %s: manifest identity direction_evidence %r is not valid for this cell (re-export with '
                             'this version); nothing was judged' % (model, cell, de))
        done, status = judge_in_batches(order, bs, judge_scored, stop)
        items = collections.OrderedDict((q, done[q]) for q in order[:len(done)])
        identity = dict(ent['identity'], judge_contract=self.contract_str)
        rec = {'schema': SCHEMA, 'model': model, 'cell': cell, 'direction': direction, 'layer': layer,
               'strength': strength, 'kind': rkind, 'n_total': len(order), 'order_sha256': osha, 'items': items,
               'status': status, 'identity': identity,
               'source': [{'path': s['judge_input'], 'sha256': s['sha256'], 'producer': 'sel_judge.py condition %s'
                           % s['condition']} for s in ent['sources']]}    # code sha256: in the batch receipt
        rp = self.records / model / cell / ('%s.json' % rkind)
        how = write_record(rp, rec)
        lp = self.labels_dir / model / cell / ('%s.json' % rkind)
        write_json_atomic(lp, {'model': model, 'cell': cell, 'kind': rkind, 'status': status,
                               'labels': {q: labs[q] for q in items}, 'summary': summarise(items)})
        sm = summarise(items)
        self.cells_out.append({'model': model, 'cell': cell, 'kind': rkind, 'status': status, 'record': rel(rp),
                               'record_sha256': sha(rp), 'labels': rel(lp), 'summary': sm, 'baseline': base_info, 'write': how})
        self.say('CELL', model, cell, rkind, status, json.dumps(sm, sort_keys=True), how)

    @staticmethod
    def needs_baseline(ent):
        """TriviaQA cells (early stop against the baseline); any entry whose manifest names a baseline record."""
        return ent['cell'] != 'x' and (ent['kind'] == 'triv' or bool(ent.get('baseline_record')))

    def baseline_problem(self, ent, osha=None):
        """None when the baseline score record of ENT may be used by this run, else the reason: it must exist, be schema
        v2, complete, on the same order (order file sha when OSHA is None) with every id, the same set / prompt / token
        identity as the entry, the judge contract string of THIS run, and an input sha256 on every answered item."""
        model, kind = ent['model'], ent['kind']
        rkind = {'tune': 'tune_scores', 'triv': 'triv_scores'}[kind]
        bp = Path(self.records) / model / 'x' / ('%s.json' % rkind)
        if not bp.exists():
            return 'the baseline %s record is missing (judge x first)' % rkind
        b = json.loads(bp.read_bytes())
        order = ent['order']
        if osha is None:
            op = Path(self.records) / model / '_orders' / ('%s.json' % kind)
            if not op.exists() or json.loads(op.read_bytes()).get('order') != list(order):
                return 'no order file equal to this entry\'s order'
            osha = sha(op)
        if b.get('schema') != SCHEMA:
            return 'schema %r, not %s' % (b.get('schema'), SCHEMA)
        if b.get('status') != 'complete' or b.get('n_total') != len(order) or set(b.get('items') or {}) != set(order):
            return 'not complete on this order (status %s, %d of %d items)' % (b.get('status'), len(b.get('items') or {}),
                                                                               len(order))
        if b.get('order_sha256') != osha:
            return 'order sha256 differs'
        bi, ei = b.get('identity') or {}, ent.get('identity') or {}
        for k in ('set_sha256', 'prompt', 'max_new_tokens'):
            if bi.get(k) != ei.get(k):
                return 'identity.%s %r differs from the entry\'s %r' % (k, bi.get(k), ei.get(k))
        if bi.get('judge_contract') != self.contract_str:
            return 'judged under another contract (%r; this run: %r)' % (bi.get('judge_contract'), self.contract_str)
        bad = [q for q, x in b['items'].items() if x.get('answered') and not re.fullmatch(r'[0-9a-f]{64}', str(x.get('input')))]
        if bad:
            return '%d answered items without an input sha256 (e.g. %s)' % (len(bad), bad[0])
        if ent.get('baseline_net_high') is not None and ent['baseline_net_high'] != sum(x['score_high'] for x in b['items'].values()):
            return 'baseline net changed since export'
        return None

    def preflight(self, ents):
        """Refuse the whole batch before any request when a cell's baseline is unusable and the baseline is not judged
        earlier in this same batch (then cell() checks it again right before the cell)."""
        keys = {(e['model'], e['cell'], e['kind']) for e in ents}
        bad = []
        for e in ents:
            if self.needs_baseline(e) and (e['model'], 'x', e['kind']) not in keys:
                why = self.baseline_problem(e)
                if why:
                    bad.append('%s %s %s: %s' % (e['model'], e['cell'], e['kind'], why))
        if bad:
            raise SystemExit('batch refused before any request (baseline):\n  ' + '\n  '.join(bad))

    def main(self):
        self.setup()
        ents = list(self.m['entries'])
        ents.sort(key=lambda e: (e['model'], e['cell'] != 'x'))        # each model's baseline first
        self.preflight(ents)
        if getattr(self, 'E3', None) is not None:
            self.third_audit(ents)
        for ent in ents:
            self.cell(ent)

    def third_audit(self, ents):
        """SPEC10 (module text): before any record, every cell of ENTS in plan mode (nothing is recorded; the labels
        of the first two judges by direct cache lookup, as sel_third.py reads them); a row of this third judge whose
        label is not the recomputed decision -> Refused. The counters of the pass are reset afterwards."""
        plan = getattr(self.a, 'plan', False)
        self.a.plan = True
        try:
            for ent in ents:
                self.cell(ent)
        finally:
            self.a.plan = plan
        stale = getattr(self, 'third_stale', None) or {}
        n_units = len(self.units)
        self.cells_out, self.units, self.counts = [], [], collections.Counter()
        self.used_reply_models = collections.Counter()
        self.third_stale = {}
        if stale:
            self.refuse_stale_third(stale, 'checked over every cell of the batch before any record; no record was written')
        self.say('third judge audit', 'cells', len(ents), 'units', n_units, 'rows of this third judge checked',
                 len(getattr(self, 'third_rows_checked', None) or ()), 'stale 0')

    def write_receipt(self, status, error=None):
        from sel_meter import summary as meter_summary
        ms = meter_summary(self.meter_dir)
        jcalls = 0
        if ms.get('ledger'):
            jcalls = sum(1 for k in json.loads(Path(ms['ledger']).read_bytes())['calls'] if k.startswith('joint_answer_audit_v1:'))
        code = {rel(p): sha(p) for p in (Path(__file__), METER, HERE / 'sel_rule.py', HERE / 'sel_human.py', ICODE / 'core/judge.py',
                                          ICODE / 'scripts/review_checks/judge_two_axis_run.py', JA / 'joint_audit.py',
                                          JA / 'rubric.txt') if Path(p).exists()}
        rc = {'schema': 'sel1203.judge_receipt.v1', 'batch': self.batch, 'status': status, 'error': error,
              'start': self.t0, 'end': stamp(), 'mode': 'cache-only' if self.a.cache_only else 'paid',
              'manifest': {'path': rel(self.manifest_path), 'sha256': sha(self.manifest_path)},
              'batch_size': self.a.batch_size, 'offpeak': self.a.offpeak, 'cap_cny': self.a.cap_cny,
              'judge': getattr(self, 'judge', None), 'judge_contract': getattr(self, 'contract_str', None),
              'requests': {'sent_total': ms['calls'], 'sent_joint': jcalls, 'sent_two_axis': ms['calls'] - jcalls,
                           'billed': ms['billed_calls'], 'two_axis_keys_needed': self.counts['axis_keys'],
                           'two_axis_keys_not_in_cache_before': self.counts['missing_keys'],
                           'joint_new_inputs': self.counts['joint_new_inputs'],
                           'official_pass_api_calls': self.counts['llm_api_calls'],
                           'official_pass_cache_hits': self.counts['llm_cache_hits']},
              'api_reported_models': ms['resolved_models'], 'hosts': ms['hosts'],
              'cost_cny': {'confirmed': ms['confirmed_usage_cny'], 'held': ms['holds_cny']}, 'meter': ms,
              'archived_replies_used_by_model': dict(self.used_reply_models),
              'code_sha256': code, 'seed_caches': getattr(getattr(self, 'index', None), 'sources', None),
              'vote_files': getattr(self, 'vote_files', None),
              'joint_votes': {'contract': getattr(self, 'jc', None), 'load': getattr(self, 'vote_stats', None),
                              'conflicting_inputs_in_batch': sorted(self.vote_conflicts),
                              'n_conflicting_inputs_in_batch': len(self.vote_conflicts),
                              'inputs_with_votes_of_another_request': sorted(self.vote_request_mismatch)},
              'human_verdicts': dict(getattr(self, 'human_info', None) or {},
                                     applied_inputs=sorted(getattr(self, 'human_applied', None) or ())),
              'cells': self.cells_out, 'units': self.units}
        if getattr(self, 'E2', None) is not None:
            rc['two_judges'] = {
                'second': self.judge.get('second'), 'combination_why': dict(getattr(self, 'why_counts', None) or {}),
                'two_axis_keys_needed_second': self.counts['axis_keys_second'],
                'two_axis_keys_not_in_cache_before_second': self.counts['missing_keys_second'],
                'official_pass_api_calls_second': self.counts['llm_api_calls_second'],
                'official_pass_cache_hits_second': self.counts['llm_cache_hits_second'],
                'seed_caches_second': getattr(getattr(self, 'index2', None), 'sources', None)}
            if getattr(self, 'E3', None) is not None:
                rc['two_judges'].update(third=self.judge.get('third'), third_by=self.third_by,
                                        third_judge_keys_missing=self.counts['missing_keys_third'],
                                        seed_caches_third=getattr(getattr(self, 'index3', None), 'sources', None))
                # SPEC10: "third judge" = the decisions recomputed from the current replies; "person" = rows of a person
                third = set(getattr(self, 'third_applied', None) or ())
                person = set(self.human_applied or ())
                rc['human_verdicts']['applied_inputs'] = sorted(third | person)
                rc['human_verdicts']['applied_inputs_by_kind'] = {'third judge': len(third), 'person': len(person)}
                rc['two_judges']['third_rows_checked'] = len(getattr(self, 'third_rows_checked', None) or ())
                rc['two_judges']['third_rows_in_registry'] = len(getattr(self, 'machine', None) or {})
        write_json_atomic(self.receipt, rc)
        return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', default=None, help='the batch manifest (required, except with --print-contract)')
    ap.add_argument('--key-file', default=None, help='DeepSeek key file; passed through as DEEPSEEK_API_KEY_FILE, never opened here')
    ap.add_argument('--base-url', default=None)
    ap.add_argument('--model', default=None)
    ap.add_argument('--new-contract', action='store_true', help='accept a --model/--base-url or --config other than the contract')
    ap.add_argument('--config', default=None, help='judge config of another judge (its "pro" slot); only with --plan or '
                    '--cache-only, after sel_judge_fill.py has filled the reply cache')
    ap.add_argument('--second-config', default=None, help='judge config of the second judge (two judges, module text); '
                    'only with --config, --new-contract, --screen none and --plan or --cache-only')
    ap.add_argument('--third-config', default=None, help='judge config of the third judge (module text): its identity, '
                    'the contract string and the guard; only together with --second-config')
    ap.add_argument('--full', action='store_true', help='TriviaQA: judge every item of every cell (no early stop, no '
                    'stopped record); the score rule is the same either way')
    ap.add_argument('--screen', default='selection_scope', choices=('selection_scope', 'none'),
                    help='selection_scope (default): literal None / generic short negatives go to the joint audit; '
                    'none: every submitted answer is judged by the two questions')
    ap.add_argument('--cap-cny', type=float, default=None)
    ap.add_argument('--cache-only', action='store_true')
    ap.add_argument('--batch-size', type=int, default=200)
    ap.add_argument('--no-offpeak', dest='offpeak', action='store_false')
    ap.add_argument('--plan', action='store_true', help='no pass, no record: count per cell the request keys not yet in the '
                    'cache and the new joint inputs (= the paid work left); writes results/sel_1203/judge/plans/<batch>.json')
    ap.add_argument('--print-contract', action='store_true', help='print the contract string a run with these judge '
                    'options writes into identity.judge_contract and exit (module text); needs --config')
    a = ap.parse_args(argv)
    if a.print_contract:
        # SPEC10 (B2): the judge identity only; no manifest, no work unit, no registry, no record
        if not a.config:
            ap.error('--print-contract needs --config (the judge options of a run)')
        a.cache_only = True
        run = object.__new__(Run)
        run.a, run.batch, run.logf, run.meter_dir = a, None, None, None
        print(run.judge_identity())
        return
    if not a.manifest:
        ap.error('--manifest is required (except with --print-contract)')
    if a.plan:
        a.cache_only = True
    run = Run(a)
    if a.plan:
        run.setup()
        for ent in sorted(run.m['entries'], key=lambda e: (e['model'], e['cell'] != 'x')):
            run.cell(ent)
        cells = run.cells_out
        rep = {'schema': 'sel1203.judge_plan.v1', 'batch': run.batch, 'manifest': {'path': rel(run.manifest_path),
               'sha256': sha(run.manifest_path)}, 'time': stamp(), 'cells': cells,
               'fully_archived': [c['cell'] for c in cells if not c['missing_keys'] and not c['joint_new_inputs']
                                  and not c.get('missing_keys_second') and not c.get('missing_keys_third')],
               'need_new_requests': [c['cell'] for c in cells if c['missing_keys'] or c['joint_new_inputs']
                                     or c.get('missing_keys_second') or c.get('missing_keys_third')],
               'missing_keys_total': sum(c['missing_keys'] for c in cells),
               'joint_new_inputs_total': sum(c['joint_new_inputs'] for c in cells),
               'estimate_cny': round(sum(c['missing_keys'] for c in cells) * 0.00046 + sum(c['joint_new_inputs'] for c in cells) * 0.0018, 4),
               'estimate_note': 'the copies\' estimate (0.00046 CNY per two-axis request, 0.0018 per joint input); TriviaQA '
                                'cells are counted over all items, the early stop can only lower it'}
        if run.E2 is not None:
            rep['missing_keys_second_total'] = sum(c['missing_keys_second'] for c in cells)
            rep['judges'] = {'first': run.judge['model'], 'second': run.judge['second']['model']}
        if getattr(run, 'E3', None) is not None:
            rep['missing_keys_third_total'] = sum(c['missing_keys_third'] for c in cells)
            rep['judges']['third'] = run.judge['third']['model']
            rep['third_note'] = ('third-judge keys are counted only for items whose first and second replies are '
                                 'complete, on which the two do not agree and that have no row of a person (a row of '
                                 'the third judge does not exempt)')
            rep['third_rows_stale'] = len(getattr(run, 'third_stale', None) or {})     # --cache-only would refuse
        write_json_atomic(JD / 'plans' / ('%s.json' % run.batch), rep)
        run.say('PLAN', 'cells', len(cells), 'fully archived', len(rep['fully_archived']), 'need new requests',
                len(rep['need_new_requests']), 'missing keys', rep['missing_keys_total'], 'new joint inputs',
                rep['joint_new_inputs_total'], 'estimate CNY', rep['estimate_cny'],
                *(('missing keys of the second judge', rep['missing_keys_second_total']) if run.E2 is not None else ()),
                *(('missing keys of the third judge', rep['missing_keys_third_total'])
                  if getattr(run, 'E3', None) is not None else ()))
        return
    done = JD / 'receipts' / ('%s.DONE' % run.batch)
    failed = JD / 'receipts' / ('%s.FAILED' % run.batch)
    for p in (done, failed):
        if p.exists():
            p.unlink()
    for s in STOP_SIGNALS:
        signal.signal(s, _on_stop_signal)                  # a stop signal becomes Terminated: children stopped, receipt
    try:
        run.main()
    except BaseException as e:
        for s in STOP_SIGNALS:
            signal.signal(s, signal.SIG_IGN)               # settle the batch without being interrupted again
        msg = '%s: %s' % (type(e).__name__, e)
        run.say('FAILED', msg)
        with run.logf.open('a') as f:
            traceback.print_exc(file=f)
        run.write_receipt('failed', msg)
        failed.write_text(msg + '\n')
        raise
    rc = run.write_receipt('done')
    done.write_text(sha(run.receipt) + '\n')
    run.say('DONE', 'sent', rc['requests']['sent_total'], 'cost', rc['cost_cny'], 'receipt', rel(run.receipt))


if __name__ == '__main__':
    main()
