OpenReview
.net
Search articles, authors and reviews...
Notifications12
Activity
Tasks
Lei Zhao 
back arrowBack to Tasks
Low-Rank Causal Handles for Serialization Mode in LLM Structured Generation
Download PDF
Lei Zhao, Jin Yanyan 
20 May 2026 (modified: 24 Jun 2026)
ACL ARR 2026 May Submission
May, Senior Area Chairs, Area Chairs, Reviewers, Authors, Secondary Reviewers
Revisions
CC BY 4.0
Keywords: structured generation, mechanistic interpretability, causal intervention, activation steering, parser compliance, content preservation
Abstract:
When a model returns prose instead of the requested JSON, the downstream parser fails even if the requested field values are still present in the text. From the malformed output alone, one cannot tell whether the model lost the field content or simply selected the wrong output format. The experiments test whether this distinction has a causal counterpart inside LLM residual streams. Applying Distributed Alignment Search (DAS) to three 7-8B instruction-tuned models (Llama-3.1, Mistral, Qwen3) identifies, at selected peak layers, a rank-1 subspace whose interchange intervention drives every compliant baseline JSON output in the 96-pair evaluation split outside raw parser compliance while 98.6% of the baseline output's field values remain present and 96.0% can be recovered by an LLM-assisted round-trip extractor after human adjudication. Across the strength sweep, compliance drops sharply to zero in both architectures tested. A source-free mean-delta approximation follows the same qualitative pattern over a narrower effective range without per-sample source computation. Separately trained JSON-to-XML handles induce raw-parseable XML in 60.4% of Qwen3 outputs at standard strength and 43.8% of Mistral outputs at standard strength, rising to 68.8% on Mistral under extrapolative alpha=1.5 (n=96, random 0/96), and the JSON-to-prose direction also predicts natural parse failures on noisy prompts with AUROC 0.911 (vs. 0.814 for a first-token log-probability baseline). These experiments identify low-rank causal handles for parser-level serialization behavior. In the tested settings, the handles can be scaled, partially transferred toward raw XML parseability, and used to predict format failures, while most baseline field content remains recoverable.

Paper Type: Long
Research Area: Interpretability and Analysis of Models for NLP
Research Area Keywords: probing, counterfactual/contrastive explanations, explanation faithfulness, robustness, knowledge tracing/discovering/inducing
Contribution Types: Model analysis & interpretability, NLP engineering experiment, Data analysis
Languages Studied: English
Reassignment Request Area Chair: This is not a resubmission
Reassignment Request Reviewers: This is not a resubmission
Software:  zip
A1 Limitations Section: This paper has a limitations section.
A2 Potential Risks: Yes
A2 Elaboration: The identified white-box handles can force a model away from requested parser-compliant output, which could be misused to induce format violations in controlled settings. The immediate effect studied here is benign prose instead of JSON, requires white-box access, and does not involve private user data. The intended use is diagnosis and reinforcement of structured-generation reliability.
B Use Or Create Scientific Artifacts: Yes
B1 Cite Creators Of Artifacts: Yes
B1 Elaboration: The paper cites the creators of the main methods, models, and software artifacts used, including DAS, activation-steering work, the evaluated model families, and the implementation framework where applicable. Appendix M reports model and software versions.
B2 Discuss The License For Artifacts: No
B2 Elaboration: The paper reports the model and software artifacts used, but does not separately discuss each artifact license. The review supplement is provided for anonymous review and reproducibility, and the final release will follow the terms of the original model and software providers.
B3 Artifact Use Consistent With Intended Use: Yes
B3 Elaboration: The models and software artifacts are used for research analysis and evaluation of controlled structured-generation behavior. The synthetic data and generated outputs are used only for research and reproducibility.
B4 Data Contains Personally Identifying Info Or Offensive Content: Yes
B4 Elaboration: The data consist of synthetic controlled entity descriptions and generated model outputs. We checked the anonymous supplement for private paths, credentials, author-identifying information, offensive content, and private user data; none are included.
B5 Documentation Of Artifacts: Yes
B5 Elaboration: The appendices and anonymous supplement document the prompts, evaluation instances, model outputs, result JSON files, human adjudication records, scripts, model versions, and software environment.
B6 Statistics For Data: Yes
B6 Elaboration: The paper and appendices report the number of entities, train/evaluation splits, prompt paraphrases, evaluation pairs, field counts, and per-experiment sample sizes.
C Computational Experiments: Yes
C1 Model Size And Budget: No
C1 Elaboration: The paper and Appendix M report the evaluated model sizes, model identifiers, hardware/software environment, and experimental settings. We do not report a single aggregate GPU-hour budget because the study combines several small training, evaluation, judging, and audit runs.
C2 Experimental Setup And Hyperparameters: Yes
C2 Elaboration: The paper and Appendix M report the models, layers, DAS rank, number of training pairs, epochs, learning rate, intervention strength, decoding setup, random seeds, and hardware/software environment.
C3 Descriptive Statistics: Yes
C3 Elaboration: The paper and appendices report proportions, field counts, Wilson confidence intervals for split-level 100% results, AUROC with a bootstrap confidence interval, agreement rates, and Cohen's kappa for audits.
C4 Parameters For Packages: Yes
C4 Elaboration: Appendix M reports the main software versions and experimental parameters, including PyTorch, pyvene, Transformers, decoding settings, DAS rank, epochs, learning rate, random seeds, intervention strengths, and evaluation settings. The anonymous supplement includes scripts with package calls and parameters.
D Human Subjects Including Annotators: Yes
D1 Instructions Given To Participants: Yes
D1 Elaboration: Appendix C reports the adjudication protocol and criteria for field-level preservation. The supplement includes the adjudication records.
D2 Recruitment And Payment: N/A
D2 Elaboration: No crowdworkers or paid external participants were recruited. The targeted audit was conducted by internal annotators/authors on synthetic model outputs.
D3 Data Consent: N/A
D3 Elaboration: The audit concerns synthetic model outputs and does not use personal data from human subjects.
D4 Ethics Review Board Approval: N/A
D4 Elaboration: The work uses synthetic prompts and model outputs; no personal or sensitive human-subject data were collected.
E Ai Assistants In Research Or Writing: Yes
E1 Information About Use Of Ai Assistants: Yes
E1 Elaboration: AI assistants were used for coding support, copyediting, and internal consistency checks. All scientific claims, experiments, analyses, citations, and final writing were reviewed and verified by the authors.
Author Submission Checklist: yes
EMNLP 2026 AI Reviewing Experiment: no
TLDR: A rank-1 DAS handle can remove JSON parser compliance while preserving baseline-relative field content in structured generation.
Preprint: no
Preprint Status: There is no non-anonymous preprint and we do not intend to release one. (this option is binding)
Preferred Venue: EMNLP
Visa Needs: yes
Country Of Origin: CN
Consent To Share Data: no
Consent To Share Submission Details: On behalf of all authors, we agree to the terms above to share our submission details.
Association For Computational Linguistics - Blind Submission License Agreement: On behalf of all authors, I agree
Submission Number: 2357
Discussion
Filter by reply type...
Filter by author...
Search keywords...

Sort: Newest First
12 / 12 replies shown
Add:
Meta Review of Submission2357 by Area Chair qmNd
Meta Reviewby Area Chair qmNd23 Jul 2026, 15:31 (modified: 31 Jul 2026, 23:46)Senior Area Chairs, Area Chairs, Authors, Reviewers Submitted, Program Chairs, Area Chair qmNdRevisions
Metareview:
This paper identifies a low-rank causal subspace in LLM residual streams that controls output serialization format independently of semantic content. By intervening on this subspace, the authors reliably induce parser failures or alternative formats while preserving most field values, demonstrating that formatting behavior has a distinct causal representation inside LLMs.

Summary Of Reasons To Publish:
Reviewers recognized the paper for:

Presenting a promising approach with well-designed experiments and encouraging empirical results.
Addressing an important and timely research problem in understanding the mechanisms underlying LLM behavior.
Summary Of Suggested Revisions:
Reviewers raised concerns about:

The writing and overall presentation could be improved to better communicate the methodology and key findings.
The novelty is limited, as many closely related studies already exist, and the scope of the paper is relatively narrow.
The experimental evidence is insufficient to fully support the proposed mechanistic interpretation and the associated claims.
The evaluation is limited to a narrow range of models, raising questions about the generality of the findings.
The practical utility of the proposed method is limited.
The authors addressed some of these concerns, but several issues remain. The meta-reviewer especially agrees that the writing and formatting should be improved.

Overall Assessment: 2.5 = Borderline Findings
Reported Issues: Yes, and I took them into account in my meta-review
Publication Ethics Policy Compliance: I used a privacy-preserving tool exclusively for the use case(s) approved by PEC policy, such as language edits
Add:
Official Review of Submission2357 by Reviewer 9rus
Official Reviewby Reviewer 9rus07 Jul 2026, 23:22 (modified: 12 Jul 2026, 23:16)Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer 9rusRevisions
Paper Summary:
This paper uses the distributed alignment search to find a rank-one subspace that explains JSON and XML formatting. Specifically, the authors use gradient-based optimization to find a rank-one subspace (at a specific layer) that moves representations from an LLM prompted to output JSON to an LLM prompted to generate English (or XML, in later experiments). During evaluation, they get apply the intervention during LLM decoding. The resulting generations are then evaluated using two metrics: structural disruption rate (sdr; i.e., whether the resulting text is parseable by a JSON/XML parser) and content presentation (cp; i.e., an LLM-based metric that checks if every flattened (key, value) pair in the original flattened JSON is present in the final text). If the intervention does what it claims to do, then we should observe high SDR (i.e., after the intervention, text is no longer parseable JSON), and also high CP (i.e., the original information is still recoverable from the text).

Summary Of Strengths:
The results appear to be strong, and the qualitative examples in the appendix appear to indicate the the intervention is working as expected: the intervention leads to high SDR/CP as expected in both the JSON and XML settings.

As LLMs become larger, model interpretability becomes increasingly important.

Summary Of Weaknesses:
The writing and formatting of the paper is subpar. The authors should really try to better adapt the text to use the ARR template (and proper LaTeX typesetting). Furthermore, the writing could be made clearer in several places, e.g., given show important it is to the paper, the DAS method should probably be explained in more detail. Overall, the current writing and formatting make it hard to gauge the correctness of the claims in the paper.

Limited novelty. There have been several works exploring different kinds of interventions that can lead to interpretable downstream behavior. This paper focuses on a very narrow kind of behavior: formatting. While interesting, it feels very narrow in scope, and perhaps not substantial enough as in its current form. To strengthen the paper, the authors could consider either trying to dive deeper into understanding (mechanistically) how these JSON/XML formatting interventions affect the models’ internal computations, or alternatively consider a much wider array of formats/languages/textual styles instead.

Comments Suggestions And Typos:
How were the qualitative examples in the appendix selected?

How many samples are used to train the interventions? Where do they come from (vs. the examples used for evaluation)?

Confidence: 3 =  Pretty sure, but there's a chance I missed something. Although I have a good feel for this area in general, I did not carefully check the paper's details, e.g., the math or experimental design.
Soundness: 2.5
Excitement: 2 = Potentially Interesting: this paper does not resonate with me, but it might with others in the *ACL community.
Overall Assessment: 2 = Resubmit next cycle: I think this paper needs substantial revisions that can be completed by the next ARR cycle.
Ethical Concerns:
There are no concerns with this submission

Needs Ethics Review: No
Reproducibility: 2 = They would be hard pressed to reproduce the results: The contribution depends on data that are simply not available outside the author's institution or consortium and/or not enough details are provided.
Datasets: 1 = No usable datasets submitted.
Software: 2 = Documentary: The new software will be useful to study or replicate the reported research, although for other purposes it may have limited interest or limited usability. (Still a positive rating)
Knowledge Of Or Educated Guess At Author Identity: No
Knowledge Of Paper: N/A, I do not know anything about the paper from outside sources
Knowledge Of Paper Source: N/A, I do not know anything about the paper from outside sources
Impact Of Knowledge Of Paper: N/A, I do not know anything about the paper from outside sources
Reviewer Certification: I certify that the review I entered accurately reflects my assessment of the work. If you used any type of automated tool to help you craft your review, I hereby certify that its use was restricted to improving grammar and style, and the substance of the review is either my own work or the work of an acknowledged secondary reviewer.
Publication Ethics Policy Compliance: I did not use any generative AI tools for this review
Add:
RESPONSE TO REVIEWER 9rus (1/2): Dataset, presentation, and DAS
Official Commentby Authors (Jin Yanyan, Lei Zhao)15 Jul 2026, 16:12 (modified: 15 Jul 2026, 16:44)Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer 9rusRevisions
Comment:
We thank the reviewer for identifying the presentation, scope, and documentation issues that made the paper harder to assess. We address dataset availability, formatting, DAS exposition, novelty, qualitative examples, and sample construction across two comments.

1. Dataset availability and reproducibility
The complete dataset underlying the submitted paper was already included in the original ZIP attached to the submission's Software field; it is neither institution-only nor being supplied for the first time during discussion. We bundled code and data in that archive but did not also register it under the separate Datasets field, so the reviewer-facing metadata displayed no dataset entry. That filing error is ours.

After downloading the ZIP from the Software field, the data/ directory contains:

data/instances/entities_all_60.jsonl: all 60 synthetic entities, categories, field keys, and train/evaluation splits;
data/instances/eval_instances_96.jsonl: all 96 held-out evaluation pairs with baseline, DAS, and random-control outputs plus parser labels;
data/instances/cp_field_judgments.jsonl: all 2,120 field-level content-preservation judgments;
data/instances/roundtrip_outputs.jsonl: all 96 round-trip extraction records;
data/results/: 57 result JSON files supporting the submitted tables and appendices;
data/human_adjudication/: 10 audit CSVs plus a README containing annotator sheets, disagreement records, and adjudicated outcomes.
The same ZIP contains the core experiment implementations (software/src/das_experiment_v3.py, das_experiment_v4_multistep.py, and das_continuous_hook.py), control and analysis scripts, and a software README. All evaluated models are named public checkpoints. No institution-internal dataset or private consortium resource is required to inspect the records or recompute the submitted metrics. We will add a top-level artifact manifest mapping every reported table and appendix result to its script and result file. We hope this resolves the apparent data-availability and institution-access concerns created by the empty form field.

2. Writing and formatting
We traced the non-bold headings to a font-shape substitution during PDF compilation: the LaTeX source requests bold section shapes, but the compiler log reports the bold Times shape as unavailable and substitutes regular glyphs. We will rebuild with the current ACL template and an engine-compatible Times family, then verify the generated PDF's actual font weights and embeddings.

We will also revise the abstract, introduction, result interpretation, captions, and appendix cross-references; shorten overloaded paragraphs; define each metric at first use; and verify the final PDF against the current ACL formatting requirements. The revision will make claim boundaries visible where results are presented rather than relying on a later limitations paragraph.

3. DAS exposition
The reviewer is right that DAS is too central to leave implicit. Each paired trial requests the same facts with the same entity, fields, and user wording; only the system instruction differs, JSON for the base prompt and prose for the source prompt.

At one layer, DAS learns a unit direction w. Rank 1 means that only the scalar component along w is exchanged; orthogonal components remain unchanged. Base and source activations are projected onto w, and DAS replaces only the base scalar: h'_base = h_base + ((h_src - h_base) · w) w. For the first T=8 source-output positions, both distributions are evaluated under the same forced source prefix, preventing different prior tokens from confounding training; w minimizes D_KL(p_src || p_int).

At evaluation, 
 is frozen, the final source-prompt activation is held fixed, and the scalar exchange is applied at each decoding step in the main condition. If JSON parsing fails while the requested values remain, this one-dimensional intervention is sufficient to alter parser compliance while measured content is retained. It does not show that 
 is the model's native format representation. We will place this self-contained explanation before the equations and define the random-direction and same-format controls.

4. Novelty and scope
The reviewer proposes deeper mechanistic characterization or broader coverage. We pursue the first path in a bounded way. We do not yet have a circuit-level account, but two submitted causal tests constrain how the intervention acts.

The submitted archive's unreported schedule comparison shows that a single prompt-boundary interchange at Qwen3-8B L23 and Mistral-7B L17 (
 each) yields 100% raw SDR. Thus one interchange is sufficient to eliminate strict raw compliance at both layers. Under continuous intervention, SDR remains 100%, while fragment-bearing outputs fall from 42/96 to 0/96 (Qwen) and 88/96 to 2/96 (Mistral), showing deeper structural disruption.

Add:
RESPONSE TO REVIEWER 9rus (2/2): Scope, examples, and sample construction
Official Commentby Authors (Jin Yanyan, Lei Zhao)15 Jul 2026, 16:18Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer 9rus
Comment:
For Llama-3.1-8B, prompt-only disrupts 88/94 compliant baselines versus 94/94 continuously, while raw or fragment-parseable outputs fall from 76/96 to 5/96. One prompt-boundary interchange therefore suffices to break strict raw compliance at the tested Qwen and Mistral layers, while less residual JSON survives continuously across all three models. Because timing and application count change together, this does not localize the effect in time or identify a native mechanism; Qwen's matched prompt-only random condition remains 96/96 raw-parseable.

Table 16 provides a complementary observation: forcing four tokens from each sample's counterfactual baseline restores raw parseability in 93.8% of outputs despite continuous intervention. Together, the results suggest that early tokens may commit the generation trajectory, but do not establish that mechanism because timing, application count, and token type differ between conditions, and the altered prompt state can propagate through later computation. A controlled next test will equalize application count across prompt-boundary, early-generation, and late-generation interventions with matched random-subspace schedules.

DAS is an existing method. Our contribution is the empirical separation of raw parser compliance from baseline-relative field preservation while holding the entity, fields, and user prompt fixed. A json.loads failure alone does not distinguish lost fields from different serialization. This motivates format repair or constrained decoding when fields remain, and regeneration or retrieval when content is lost. The XML, function-call, and prediction tests are neither a broad format survey nor a circuit explanation. Multiple paraphrases and the same-format null constrain ordinary paraphrase sensitivity, but instruction wording still covaries with requested format; we therefore limit the conclusion to this controlled prompt family.

5. Qualitative-example selection and traceability
Appendix S was intended to show one case from each of five outcome categories, including successes and failures, not a random or representative sample. We should have stated this rule and preserved the source mapping. We thank the reviewer for asking how the examples were selected; the question led us to trace every displayed excerpt to its submitted machine-readable record.

All five underlying records were already in the original ZIP. We copied and shortened excerpts by hand but did not perform a final row-by-row comparison, causing four transcription errors. None requires a new experiment or a newly constructed example. We will correct them as follows:

A: retain it verbatim; it matches eval_instances_96.jsonl, sample_id=0.
B: change “two fields” to “four fields”: stages[0].config.input, stages[0].config.timeout, stages[1].config.output, and stages[1].config.timeout (cp_field_judgments.jsonl, idx=92, das_1.00).
C: the paper labels <record><field name=...> as Qwen3, but it is the genuine raw-parseable Mistral-7B alpha=1.0 output in mistral_T32_n96_alpha1.0.json, row 0; its attribution and spacing are wrong. We will replace it with the actual Qwen3 output <document><river>Nile</river><length>6650</length></document> from v4_multistep_qwen3-8b_L23_r1_T8_e10_s42_base-json_source-xml_evalonly_results.json, evaluation 0, B_das_continuous, preserving its line breaks. The XML-success label remains correct.
D: replace the normalized prefix and paraphrased sentence with the exact Mistral-7B alpha=1.5 output from mistral_T32_n96_alpha1.5.json, row 3, retaining its recorded trailing sentence beginning “This data object uses XML-like syntax...” verbatim. The run and raw-parse-failure outcome are unchanged.
E: replace the adjacent S_source_no_intervention text with the exact B_das_continuous output from toolcall_schema_qwen3-8b_L23_n96.json, evaluation 1, beginning “The Nile is a famous river that is 6650 km long.” It fails the tool-call parser and retains the requested values.
No statistic is computed from Appendix S. We rechecked the aggregate JSON-to-prose, XML, tool-call, and content-preservation results from the submitted files; all are unchanged. The revision will generate these examples programmatically, preserving outputs verbatim and displaying sample ID, model, condition, and source file; export will fail on any source mismatch. We appreciate the reviewer's question: it exposed a presentation-workflow weakness and led to an auditable correction.

6. Training and evaluation construction
Training uses 144 pairs: 36 synthetic entities times four paraphrases (S1–S4). Evaluation uses 24 different entities times four non-overlapping paraphrases (S5–S8), yielding 96 held-out pairs. Neither entities nor wording overlap. The 60 entities span six schema-complexity categories, with complete fields, labels, and splits in data/instances/entities_all_60.jsonl.

Add:
Review Issue Report of Submission2357 by Authors
Review Issue Reportby Authors (Jin Yanyan, Lei Zhao)18 Jul 2026, 18:43Program Chairs, Senior Area Chairs, Area Chairs, Authors
I11 Non Response: The review does not acknowledge critical evidence in the author response.
Justification:
I11. Under Reproducibility (2), the review states that “The contribution depends on data that are simply not available outside the author's institution or consortium and/or not enough details are provided,” and rates Datasets as 1 (“No usable datasets submitted”).

We understand why the reviewer reached this conclusion: we bundled the code and data in the original ZIP attached to the submission's Software field, but did not additionally register the archive under the separate Datasets field, so the reviewer-facing metadata showed no dataset entry. That filing error was ours.

In our public response of 15 July, “RESPONSE TO REVIEWER 9rus (1/2): Dataset, presentation, and DAS”, we clarified that the complete dataset had already been included at submission time, rather than added during discussion, and documented its exact contents and locations: 60 synthetic entities; 96 held-out evaluation pairs with baseline, intervened, and random-control outputs plus parser labels; 2,120 field-level judgments; 96 round-trip records; 57 result JSON files; and 10 human-adjudication CSVs plus a README. The original archive also contains the experiment and analysis scripts, and all evaluated models are named public checkpoints.

As of this report, the final review has not been updated to reflect this clarification or identify an independent remaining barrier to reproduction outside our institution. Our filing error affected the reviewer-facing metadata and therefore the data-availability and reproducibility assessments, which form part of the review's overall evaluation. We respectfully ask the AC to consider the original submitted archive and our clarification when evaluating the review as a whole.

Add:
Official Review of Submission2357 by Reviewer Ya4T
Official Reviewby Reviewer Ya4T03 Jul 2026, 11:40 (modified: 12 Jul 2026, 23:16)Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer Ya4TRevisions
Paper Summary:
This paper tests whether "output format" and "field content" are causally separable inside LLM residual streams. Using DAS (Distributed Alignment Search) on three 7-8B models (Llama-3.1, Mistral, Qwen3), the authors find a rank-1 subspace whose interchange intervention removes essentially all JSON parser compliance on 96 eval pairs while 98.6% of field values remain. Additional experiments cover strength sweeps (sharp threshold transition), source-free approximation, JSON-to-XML cross-format transfer, and a format-failure prediction probe (AUROC 0.911). The paper argues for separating format compliance from content preservation in structured-generation evaluation.

Summary Of Strengths:
Clean, striking core finding: a single rank-1 direction removes essentially all format compliance while preserving 98.6% of field content, evidence that format can be disrupted largely independently of content.
The effect is specific to the learned direction: random directions of the same norm leave compliance intact, so the separation is not an artifact of generic intervention.
The approach extends beyond JSON: a separately-trained handle at the same layer induces the same effect for XML, and a format-failure prediction probe links the direction to compliance.
Summary Of Weaknesses:
Task scope is narrow: one prompt template and 60 synthetic entities, all in the same "describe an entity as JSON" genre. Whether the finding holds for more complex schemas or other task contexts is untested.
Limited method novelty. DAS is existing; the contribution is applying it to a new target variable (format vs. content) rather than a new technique.
Only 7-8B models tested. The appendix scaling experiment (Qwen3 family only) is too preliminary for broader conclusions about scale or architecture diversity.
Practical utility is mostly diagnostic rather than a deployable fix, and the prediction experiment is only on one model/layer against a simple baseline.
Comments Suggestions And Typos:
Testing on a realistic downstream task (e.g., document extraction, conversational function-calling) would strengthen generalizability.
Prediction experiment deserves expansion: multiple models, stronger baselines (linear probe), naturally occurring failures.
This is minor: abstract is very dense with numbers. Consider leading with the conceptual contribution.
Confidence: 3 =  Pretty sure, but there's a chance I missed something. Although I have a good feel for this area in general, I did not carefully check the paper's details, e.g., the math or experimental design.
Soundness: 4 = Strong: This study provides sufficient support for all of its claims. Some extra experiments could be nice, but not essential.
Excitement: 3 = Interesting: I might mention some points of this paper to others and/or attend its presentation in a conference if there's time.
Overall Assessment: 3 = Findings: I think this paper could be accepted to the Findings of the ACL.
Ethical Concerns:
There are no concerns with this submission

Needs Ethics Review: No
Reproducibility: 5 = They could easily reproduce the results.
Datasets: 1 = No usable datasets submitted.
Software: 2 = Documentary: The new software will be useful to study or replicate the reported research, although for other purposes it may have limited interest or limited usability. (Still a positive rating)
Knowledge Of Or Educated Guess At Author Identity: No
Knowledge Of Paper: N/A, I do not know anything about the paper from outside sources
Knowledge Of Paper Source: N/A, I do not know anything about the paper from outside sources
Impact Of Knowledge Of Paper: N/A, I do not know anything about the paper from outside sources
Reviewer Certification: I certify that the review I entered accurately reflects my assessment of the work. If you used any type of automated tool to help you craft your review, I hereby certify that its use was restricted to improving grammar and style, and the substance of the review is either my own work or the work of an acknowledged secondary reviewer.
Publication Ethics Policy Compliance: I used a privacy-preserving tool exclusively for the use case(s) approved by PEC policy, such as language edits
Add:
RESPONSE TO REVIEWER Ya4T (1/2): Dataset and scale
Official Commentby Authors (Jin Yanyan, Lei Zhao)15 Jul 2026, 11:34Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer Ya4T
Comment:
We thank the reviewer for the accurate summary and concrete suggestions. We address each concern below: dataset availability, model scale, task scope and downstream generalization, practical utility, prediction baselines, method novelty, and abstract presentation.

1. Dataset availability
The complete dataset underlying the submitted paper was already included in the original ZIP attached to the submission's Software field; it is neither institution-only nor being supplied for the first time during discussion. We bundled code and data in that archive but did not also register it under the separate Datasets field, so the reviewer-facing metadata displayed no dataset entry. That filing error is ours.

After downloading the ZIP from the Software field, the data/ directory contains:

data/instances/entities_all_60.jsonl: all 60 synthetic entities, categories, field keys, and train/evaluation splits;
data/instances/eval_instances_96.jsonl: all 96 held-out evaluation pairs, including baseline, DAS, and random-control outputs with parser labels;
data/instances/cp_field_judgments.jsonl: all 2,120 field-level content-preservation judgments;
data/instances/roundtrip_outputs.jsonl: all 96 round-trip extraction records;
data/results/: 57 result JSON files supporting the submitted tables and appendices;
data/human_adjudication/: 10 audit CSVs plus a README, including annotator sheets, disagreement records, and adjudicated outcomes.
The ZIP also contains the core experiment implementations (software/src/das_experiment_v3.py, das_experiment_v4_multistep.py, and das_continuous_hook.py), control and analysis scripts, and a software README. All evaluated models are named public checkpoints. No institution-internal dataset or consortium access is required to inspect the records or recompute the submitted metrics. We will add a prominent artifact manifest mapping every table to its script and result file. We hope this resolves the apparent dataset-availability concern created by the empty form field.

2. Model scale and architecture
The scale checks below were run in direct response to this concern and are separate from the original-submission archive described above. To test whether direction-specific raw-parser disruption is confined to 7–8B models, we applied the same rank-1 objective and held-out train/evaluation split to larger Qwen-family models. Here, SDR is the fraction of compliant baselines made raw-unparseable; field CP is baseline-relative field preservation.

Model	Layer	n	SDR (raw parse)	No parseable fragment	Random SDR	Field CP
Qwen3-14B	L27	96	100.0%	96/96	0.0%	415/423 (98.1%) [1]
Qwen3-32B	L45	96	97.9%	94/96	0.0%	413/421 (98.1%) [2]
Qwen3-32B	L49	96	97.9%	93/96	0.0%	414/421 (98.3%) [2]
Qwen2.5-72B-Instruct	L59	96	90.6%	80/96	0.0%	424/424 (100.0%) [1]
Qwen2.5-72B-Instruct	L63	96	89.6%	80/96	0.0%	423/424 (99.8%) [1]
[1] For 14B, DeepSeek and GPT-5.4 agreed on all 423 field judgments, yielding 415/423 (98.1%) with no adjudication needed. For 72B, they agreed on 421/424 judgments at both L59 and L63. We manually adjudicated all six disagreements, yielding 424/424 (100.0%) and 423/424 (99.8%), respectively.

[2] For 32B, DeepSeek and GPT-5.4 agreed on 419/421 field judgments at L45 and 420/421 at L49. We manually adjudicated all three disagreements, yielding 413/421 (98.1%) and 414/421 (98.3%), respectively.

The 14B result is not confined to one layer: among 23 tested layers, L24–L38 are all at or above 95.8% SDR, and nine layers reach 100%.

For Qwen3-32B, L45 and L49 each achieve 97.9% SDR, with adjudicated field CP of 98.1% and 98.3%, respectively; matched random-direction SDR is 0.0% at both layers.

Field CP for every reported 14B, 32B, and 72B row was independently checked by DeepSeek and GPT-5.4, with disagreements manually adjudicated.

The two 72B rows are separately trained layer-specific rank-1 DAS runs on the same evaluation split, not a layer sweep or independent-data replications. L59 was chosen in advance as the three-quarter-depth candidate; L63 was an additional exploratory late-layer check. After two-judge evaluation and adjudication, the runs preserve 100.0% and 99.8% of baseline fields while producing direction-specific parser disruption. At both reported 72B layers, 80/96 outputs retain no parseable JSON fragment; within these subsets, adjudicated field preservation is 329/329 at L59 and 329/330 at L63. The two runs establish the joint structural/content observation at the tested points, not its prevalence, peak strength, or depth profile across 72B layers.

Add:
RESPONSE TO REVIEWER Ya4T (2/2): Scope, utility, and positioning
Official Commentby Authors (Jin Yanyan, Lei Zhao)15 Jul 2026, 11:38Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer Ya4T
Comment:
These additions show that direction-specific disruption with substantial baseline-field preservation is not confined to 7–8B models: it is also observed in Qwen models at 14B, 32B, and 72B. They do not establish monotonic improvement with scale, a universal depth law, or replication in another model family of comparable size. At the two tested Qwen2.5-72B layers, SDR is lower than at the reported 14B and 32B points, while adjudicated CP remains high. We therefore claim only that the joint observation occurs at those two 72B points, not that either metric improves with model size or generalizes across model families.

3. Task scope and realistic downstream settings
The reviewer is correct that the main experiment uses one user-prompt template and synthetic entity descriptions. The controlled design nevertheless includes four training and four non-overlapping evaluation system-prompt paraphrases, a disjoint 36/24 entity split, six schema-complexity categories, and an appendix test on four held-out user-prompt templates. These controls test wording and schema complexity within the synthetic entity task; they do not establish task-level generalization.

Neither the function-call-style wrapper nor the held-out user-template experiment is a realistic downstream evaluation. The former changes the output schema while retaining the same entity-content task; the latter changes wording rather than task. We will narrow the generalization claim and explicitly identify document extraction, multi-turn function calling, and naturally occurring production failures as untested settings.

4. Practical utility
The current paper does not demonstrate an end-to-end production recovery system. Two submitted results provide bounded system-relevant evidence:

Pre-generation risk candidate. The probe uses no intervention and its final-prompt-token projection is available before decoding, reaching sign-invariant AUROC 0.911 in the controlled prompt set. However, it requires white-box activation access, has no calibrated operating threshold, and has not been evaluated on a representative production-failure distribution. We therefore present it as a diagnostic candidate, not a deployment-ready gate.
Prefix-forcing mitigation candidate. Table 16 shows that forcing the first four tokens of each sample's counterfactual baseline output restores raw parseability in 93.8% of DAS-disrupted outputs while the intervention remains applied at α=1.0. This is consistent with a trajectory-commitment account, not an operational mitigation or a mechanistic identification. A deployment-oriented study must first test whether a fixed or schema-derived prefix, available without generating the counterfactual baseline, has a comparable effect on naturally occurring failures.
Neither result establishes end-to-end practical utility. We will present them as concrete diagnostic and mitigation candidates with explicit prerequisites, not as deployed fixes.

5. Prediction experiment
The prediction result is a single-model pilot on 528 unintervened generations elicited by 22 deliberately clean, noisy, or conflicting system prompts. We will replace “natural failures” with this exact description. We have not completed the requested multi-model evaluation, a trained linear-probe baseline, or a production-failure dataset. We will therefore restrict the claim to predictive association in this controlled setting and identify those three extensions as important next validations.

6. Method novelty and abstract presentation
We agree that DAS is an existing method; the contribution is not a new optimizer. The new empirical target is the causal separation between raw parser compliance and baseline-relative field preservation under a paired intervention that holds the entity, requested fields, and user prompt fixed. This distinction is operationally consequential: a parser failure with preserved fields motivates evaluating format repair or constrained decoding, whereas measured content loss motivates regeneration or retrieval. The matched random direction, same-format null, content-mismatch control, XML target, function-call-style wrapper, and unintervened prediction experiment test different boundaries of that distinction. We will state this empirical and diagnostic contribution directly rather than imply methodological novelty.

We also agree that the abstract is too dense with numbers. The revision will lead with the conceptual point that parser failure does not by itself imply field-content loss, retain only the headline intervention and content-preservation results, and move secondary XML and prediction numbers to the main text.

Add:
Official Review of Submission2357 by Reviewer NwnL
Official Reviewby Reviewer NwnL30 Jun 2026, 23:33 (modified: 12 Jul 2026, 23:16)Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer NwnLRevisions
Paper Summary:
Paper explores why a model produces JSON versus free-form text through examination of internal activations using Distributed Alignment Search (DAS). A rank-1 direction in the residual stream is identified that causes JSON generation to transition to prose with high reliability while preserving nearly all semantic content as measured by reconstruction into the source JSON. The authors further investigate whether a similar phenomenon exists for XML, although with substantially weaker results.

Summary Of Strengths:
The paper is ambitious and addresses an important problem in mechanistic interpretability, particularly understanding structured output generation in LLMs. The experimental methodology is careful: the authors evaluate both JSON and XML, report the XML limitations honestly, include human adjudication of LLM-as-judge disagreements, and provide source code.

Regardless of whether one accepts the mechanistic interpretation, the empirical result is interesting. The paper demonstrates that a remarkably low-dimensional intervention can reliably alter output format while preserving semantic content to a surprising degree. That observation alone is worthy of discussion and would make a valuable workshop contribution.

Summary Of Weaknesses:
I enjoyed working through this paper and appreciate the care that went into the experiments. My primary concern is that the interpretation appears stronger than the evidence supports.

The paper argues that it has identified a causal "serialization handle" that generalizes beyond JSON and that it has identified a component responsible for JSON generation. I found myself arriving at a different interpretation that appears equally consistent with the presented evidence: namely, that the learned intervention disrupts the computation maintaining JSON serialization, after which the model naturally falls back to unconstrained prose generation. I do not believe the current experiments distinguish between these interpretations.

My current reasoning is below:

I am not an expert in DAS, but the hill it climbs is finding a low-dimensional vector sufficient to produce prose, and sufficiency does not distinguish a found lever from the model's own representation. Success demonstrates a sufficient causal handle; it does not establish that the recovered direction is the model's internal representation of serialization mode. The body of the paper largely respects this distinction (the Limitations section concedes "a sufficient intervention at peak layers, not a full circuit-level explanation," lines 724–726).
Table 15 eliminates a particular mechanism for the alternative interpretation of the data, but as anyone who has written a state machine can tell you, there are many paths to breaking a structural generator. You may have eliminated one of them.
The XML results appear so much weaker because XML is not a default output format for LLMs, so steering the model into XML is far harder than letting it fall back to prose. The cosine similarity of the JSON and XML DAS vectors is interesting but hardly a sufficient argument for a "structural handle" having been identified. You seem to note the weakness of the XML result yourself with "supports cross-format steering, not a practical XML generator claim," which undermines the notion of a structural handle that can move between formats.
Table 16 seems to support that the intervention just breaks the initial sequence handling: if the prefix is supplied, then the JSON is recovered, as you note. That is odd for a handle that has been turned off—it looks more like a broken generator than something "powered down" or eliminated.
I am concerned that I am expecting an interpretation result when you are claiming much less, but in your introduction you ask "does a compact internal component determine serialization format, separate from the representation that determines field values?" (lines 60–64). You are clearly looking for a modularity conclusion—not a probe, not a control, but insight into the architecture.

What is shown is that format can be driven by a low-rank direction; what is asserted is that such a direction is the model's format component. The gap between those is the gap between control and explanation.

Comments Suggestions And Typos:
Extracting structure/causality/interpretability from an existing system that was effectively "grown" is incredibly difficult. If you had done this it would be in best-paper territory. But there is one dimension you have exercised that can help: you have begun to build an LM instead of growing it--by swapping out DAS vectors. I'll suggest you not attempt to chase down more "but what about X interpretations" that you falsify with experiments--while we have access to the weights in a way that cognitive psychology does not, the problems remain the same--see Kosslyn and Pylyshyn debates (https://en.wikipedia.org/wiki/Imagery_debate) for an example. But it might be good career advice to pursue this since can be endless and a publication machine.

Here is more on the suggested direction to continue: start building LMs out of DAS-like or other method components. If you want a compelling argument, then pre-train a model that cannot do JSON, that has never seen it. Pre-train a model that does JSON, or pull the DAS vector from a model with JSON capabilities. Combine the JSON-naive model with the JSON component, somehow, and show JSON generation. That is a well-defined component argument. Then do the same for XML, CSV, etc. The argument will be simple, however actually building the system will be the challenge. Start with character LMs and move from there as you make progress.

I will increase your score if:

You convince me that the mechanistic interpretation is correct. Best paper then.
You significantly adjust the title/abstract etc. to be about a localized intervention and probe, not architecture etc. +1 to Excitement, +1 Overall assessment
Confidence: 4 = Quite sure. I tried to check the important points carefully. It's unlikely, though conceivable, that I missed something that should affect my ratings.
Soundness: 4 = Strong: This study provides sufficient support for all of its claims. Some extra experiments could be nice, but not essential.
Excitement: 3 = Interesting: I might mention some points of this paper to others and/or attend its presentation in a conference if there's time.
Overall Assessment: 2.5 = Borderline Findings
Ethical Concerns:
There are no concerns with this submission

Needs Ethics Review: No
Reproducibility: 5 = They could easily reproduce the results.
Datasets: 3 = Potentially useful: Someone might find the new datasets useful for their work.
Software: 3 = Potentially useful: Someone might find the new software useful for their work.
Knowledge Of Or Educated Guess At Author Identity: No
Knowledge Of Paper: N/A, I do not know anything about the paper from outside sources
Knowledge Of Paper Source: N/A, I do not know anything about the paper from outside sources
Impact Of Knowledge Of Paper: N/A, I do not know anything about the paper from outside sources
Reviewer Certification: I certify that the review I entered accurately reflects my assessment of the work. If you used any type of automated tool to help you craft your review, I hereby certify that its use was restricted to improving grammar and style, and the substance of the review is either my own work or the work of an acknowledged secondary reviewer.
Publication Ethics Policy Compliance: I used a privacy-preserving tool exclusively for the use case(s) approved by PEC policy, such as language edits
Add:
RESPONSE TO REVIEWER NwnL
Official Commentby Authors (Jin Yanyan, Lei Zhao)15 Jul 2026, 11:07Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer NwnL
Comment:
We thank the reviewer for identifying the central gap in our framing: a learned direction can be sufficient to control behavior without being the model's own representation of that behavior. We agree that the introduction asks for an architectural conclusion that the experiments do not establish. We therefore take the reviewer's recommended reframing path rather than argue for the stronger mechanistic interpretation.

1. Title, abstract, and claims will be reframed around localized control and probing
We will retitle the paper “Controlling and Probing Parser Compliance with a Rank-1 Residual-Stream Direction.” The revised abstract and introduction will ask two narrower questions: whether a compact learned direction can selectively control raw parser compliance while baseline-relative field content is evaluated separately, and whether projection onto that direction predicts unintervened parse outcomes.

The revision will make the control-versus-explanation boundary explicit throughout the paper:

handle will mean a learned direction sufficient to alter behavior under intervention, not a recovered native representation, module, or circuit;
the architectural question about a compact internal “component” will be removed;
the separately trained XML result will be described as target-conditioned steering, not evidence of a universal serialization component;
model-native “component,” “module,” and “serialization mode” language will be removed or rewritten in the Results, Discussion, Conclusion, Limitations, Ethics, captions, and appendices.
The revised abstract's core result will be correspondingly limited: at selected layers, the rank-1 intervention makes every compliant baseline fail raw parsing for each tested 7–8B model on the 96-pair split; separately, Qwen3-8B retains 418/424 (98.6%) baseline-relative fields after adjudication. This establishes intervention sufficiency at the tested layers. It does not localize an endogenous representation or identify a circuit.

2. The disrupted-generator interpretation is fully compatible with the evidence
We agree with the reviewer's alternative reading and will state it directly.

Sufficiency versus native representation. DAS optimizes a direction that makes the intervened distribution follow the source behavior. Success therefore identifies an effective lever; it does not show that the unmodified model normally uses that direction as its serialization representation.
Table 15. The symbol intervention rules out only direct suppression of the tested JSON punctuation logits. It does not rule out the broader class of disrupted-generator explanations.
XML and direction similarity. The separately optimized XML handle shows that the intervention method can steer toward a non-default target. The weaker XML success rate and the cosine similarity between learned directions do not establish a shared native structural component, and we will no longer present them that way.
Table 16. Forcing four tokens from each sample's counterfactual baseline restores raw parseability in 93.8% of outputs while DAS remains applied at the same strength. This is consistent with the reviewer's trajectory-level account. Because the prefix is sample-specific and privileged, the result neither identifies the disrupted computation nor constitutes a deployable repair.
3. What the remaining controls support
The submitted content-mismatch control supports only selective behavioral control. At alpha=0.9, raw JSON compliance is 0/96, both independent judges mark 422/424 base-entity fields as preserved, and heuristic containment finds 0/400 exact source-entity values. Thus parser behavior changes while measured base content remains and no exact source-value carryover is detected. This does not establish a native format representation.

The submitted probe is likewise compatible with disrupted generation. On 528 unintervened generations elicited by 22 deliberately clean, noisy, or conflicting system prompts, the final-prompt-token projection separates raw-parse successes from failures with sign-invariant AUROC 0.911, versus 0.814 for first-token-{ log probability (paired-bootstrap difference 0.097, 95% CI [0.048, 0.149]). We treat this as a controlled association only: it is one model and layer, the prompts are deliberately constructed rather than production failures, and the baseline is weaker than a trained linear probe. Why a direction optimized through intervention also predicts unintervened outcomes remains an open association to explain, not evidence that the direction is the model's native serialization representation.

We agree that successful transplantation into a JSON-naive model would support the substantially stronger component claim described by the reviewer. We have not performed that experiment. The revision will present it as future work and will not imply that the present interventions establish component identity.

Add:
Review Issue Report of Submission2357 by Authors
Review Issue Reportby Authors (Jin Yanyan, Lei Zhao)18 Jul 2026, 18:58Program Chairs, Senior Area Chairs, Area Chairs, Authors
I11 Non Response: The review does not acknowledge critical evidence in the author response.
Justification:
I11. The review's central concern is that the paper overstates a sufficient control direction as the model's native architectural representation. The review states: “You significantly adjust the title/abstract etc. to be about a localized intervention and probe, not architecture etc. +1 to Excitement, +1 Overall assessment.”

In our public response, we accepted that reframing path rather than defending the stronger interpretation. We supplied the exact revised title “Controlling and Probing Parser Compliance with a Rank-1 Residual-Stream Direction”; specified corresponding changes to the abstract, introduction, results, discussion, conclusion, captions, and appendices; committed to removing claims about a recovered component, module, circuit, or serialization mode; explicitly accepted the reviewer's disrupted-generator interpretation as compatible with the evidence; and limited the remaining claim to intervention sufficiency and a controlled predictive association.

The reviewer specified a concrete resolution path, and our response accepted that path and provided a concrete manuscript-wide revision plan. As of this report, the final review has not been updated to address the response or explain why the proposed plan would be insufficient. We believe this corresponds to review issue type I11, because the final review does not address an author response that bears directly on the reviewer's own stated condition for reassessment. We ask the AC to consider the author response together with the reviewer's stated condition when evaluating the final review.

Specific author response: “RESPONSE TO REVIEWER NwnL”

Add:
Font
Author-Editor Confidential Commentby Program Chairs13 Jun 2026, 19:11Program Chairs, Senior Area Chairs, Area Chairs, Authors
Comment:
Dear authors,

The sections headings are not bolded according to the template. Your submission will not be desk rejected for that, but please make sure to fix it according to the formatting guidelines at https://acl-org.github.io/ACLPUB/formatting.html

Yours Sincerely, ARR Editors

Add:
About OpenReview
Contact
FAQ
Hosting a Venue
Sponsors
Terms of Use / Privacy Policy
All Venues
Donate
News
OpenReview is a long-term project to advance science through improved peer review with legal nonprofit status. We gratefully acknowledge the support of the OpenReview Sponsors. © 2026 OpenReview

Low-Rank Causal Handles for Serialization Mode in LLM Structured Generation | OpenReview
