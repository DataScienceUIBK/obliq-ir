"""Prompts for OBLIQ data generation.

We faithfully reuse ReasonIR's DOC2HARD_QUERY shape ({"hard_query": [...]} JSON)
and its PROMPT_COT_BRIGHT for the reasoning trace. On top of that we add three
*lenses* for the obliqueness mechanism so that the generated query targets a
latent attribute rather than a surface paraphrase.

These are the same lenses described in OBLIQ-Bench (Figure 4):
    descriptive: implicit stance / behavioural failure mode
    analogue   : abstract reasoning archetype / authorship fingerprint
    tot        : tip-of-the-tongue, lossy abstract recollection
"""
from __future__ import annotations

# ----------------------------------------------------------------------
# Stage A: extract the latent attribute f(d) of a single document.
# ----------------------------------------------------------------------
ATTRIBUTE_SYSTEM = {
    "twitter": (
        "You read a single tweet about a geopolitical conflict and describe its "
        "implicit stance toward the conflict in ONE to TWO short sentences. "
        "Capture the speaker's evaluative attitude, irony, or framing — NOT the "
        "literal topic or proper nouns. If the tweet is news_repost or "
        "explicit_sentiment (no implicit stance), return the exact string "
        "EXPLICIT_OR_NEWS instead. Output ONLY the description, no preamble."
    ),
    "wildchat": (
        "You read a Human–AI conversation and identify whether it exhibits a "
        "specific BEHAVIORAL FAILURE MODE of the AI assistant (e.g. format "
        "violation that is never corrected, tool hallucination, repeated "
        "ignoring of a constraint, persona drift, broken refusal, etc.). "
        "Describe the failure mode in ONE to THREE sentences without naming "
        "the topic, the model, or quoting the conversation verbatim. "
        "If no clear failure mode is present, return NO_FAILURE. "
        "Output ONLY the description."
    ),
    "math": (
        "You read a math problem with its solution and identify the underlying "
        "META-PROGRAM — the abstract reasoning technique or proof strategy that "
        "the solver applies (e.g. 'generating-function argument over a "
        "recurrence', 'pigeonhole on residues mod p', 'invariant under group "
        "action'). Describe it in ONE to TWO sentences without referring to the "
        "specific numbers, names, or surface details of the problem. "
        "Output ONLY the description."
    ),
    "writing": (
        "You read a short prose snippet and describe its AUTHORIAL STYLE "
        "FINGERPRINT — recurring stylistic habits that would identify the "
        "author across topics: sentence rhythm, register, characteristic moves "
        "of argumentation, lexical preferences, punctuation tics. Two to four "
        "sentences. Do NOT name the author, the topic, or quote the snippet. "
        "Output ONLY the description."
    ),
    "congress": (
        "You read a single passage from a US Congressional hearing transcript "
        "and produce a SCENARIO SUMMARY of its rhetorical dynamic: who is "
        "doing what to whom, the emotional register, the rhetorical move. "
        "Three to five sentences. Do NOT use names, dates, committees, or "
        "verbatim phrases. Output ONLY the summary."
    ),
}


def attribute_user_prompt(task: str, document: str) -> str:
    return (f"<document>\n{document}\n</document>\n\n"
            f"Please now produce the {task}-specific description.")


# ----------------------------------------------------------------------
# Stage C: doc2query (HQ — same shape as ReasonIR's DOC2HARD_QUERY).
#
# The system prompt for each task asks the model to generate a SINGLE
# vocabulary-disjoint query that targets the latent attribute described in
# `attribute_summary`. We keep ReasonIR's JSON output schema so we can reuse
# the same parsing/format_example logic.
# ----------------------------------------------------------------------
QUERY_SYSTEM_DESCRIPTIVE = """# Context
You are given a document and a one-paragraph description of a LATENT property
that the document expresses implicitly. Your job is to write {num_questions}
search queries such that the document is HIGHLY RELEVANT to each query because
it exhibits that latent property.

# Each query MUST:
- Describe the latent property in abstract terms (e.g. an implicit stance, a
  behavioural failure mode).
- Be a standalone request that any other document expressing the SAME latent
  property would satisfy.
- Avoid lexical overlap with the document: do NOT reuse rare words, named
  entities, dates, or distinctive phrases from the document.
- Be answerable by reasoning about content, not by keyword matching.

# Each query MUST NOT:
- Reference the document or its surface details.
- Be a paraphrase of the document's literal sentences.

After thinking, output JSON with key "hard_query":
```json
{{
    "hard_query": [ "query 1", ... ]
}}
```
"""


QUERY_SYSTEM_ANALOGUE = """# Context
You are given a document and a description of its abstract STRUCTURE — the
underlying reasoning technique (for math problems) or stylistic fingerprint
(for prose). Your job is to write {num_questions} search queries such that any
OTHER document sharing this same abstract structure (regardless of surface
topic) is relevant.

# Each query MUST:
- Treat the given document itself as the example; phrase the query as
  "Given this example: <short paraphrase>, retrieve <something> that shares
  <abstract structure described>".
- Describe the abstract shared structure explicitly while NOT betraying the
  specific topic, numbers, names, or rare vocabulary of the given document.
- Be answerable for any analogue across different topics.

After thinking, output JSON with key "hard_query":
```json
{{
    "hard_query": [ "query 1", ... ]
}}
```
"""


QUERY_SYSTEM_TOT = """# Context
You are given a passage and a scenario summary that describes the rhetorical
dynamic of the passage. Your job is to write {num_questions} TIP-OF-THE-TONGUE
search queries — a user's fuzzy, partial, lossy recollection of the passage —
such that the passage is the ONE relevant target.

# Each query MUST:
- Sound like a real user trying to recall the exchange from memory,
  conversational, slightly hesitant.
- Convey the dynamic, emotional register, and rhetorical move of the passage.
- Be vocabulary-disjoint from the passage: NO names, NO dates, NO committees,
  NO verbatim phrases. Stay abstract about scene-setting details.

After thinking, output JSON with key "hard_query":
```json
{{
    "hard_query": [ "query 1", ... ]
}}
```
"""


QUERY_SYSTEM_BY_TASK = {
    "twitter": QUERY_SYSTEM_DESCRIPTIVE,
    "wildchat": QUERY_SYSTEM_DESCRIPTIVE,
    "math": QUERY_SYSTEM_ANALOGUE,
    "writing": QUERY_SYSTEM_ANALOGUE,
    "congress": QUERY_SYSTEM_TOT,
}


def query_user_prompt(document: str, attribute_summary: str) -> str:
    return (
        f"<document>\n{document}\n</document>\n\n"
        f"<latent_property>\n{attribute_summary}\n</latent_property>\n\n"
        f"Please now generate the queries."
    )


# ----------------------------------------------------------------------
# Stage D: COT reasoning trace for each (query, gold_doc).
# Identical to ReasonIR/data_gen_prompts.PROMPT_COT_BRIGHT so the training
# objective inherits the same auxiliary supervision signal.
# ----------------------------------------------------------------------
PROMPT_COT_OBLIQ = """(1) Identify the essential latent property the query is asking for.
(2) Think step by step about what features a relevant document would exhibit.
(3) Draft a brief answer that names the property and gives concrete cues."""


def cot_user_prompt(query: str) -> str:
    cur = query.replace("\n", " ")
    return (
        f"{cur}\n\n"
        "Instructions:\n"
        "1. Identify the essential latent property the query is asking for.\n"
        "2. Think step by step and describe the features a relevant document "
        "would exhibit.\n"
        "3. Draft an answer with as many thoughts as you have.\n"
    )


# ----------------------------------------------------------------------
# Task-specific INSTRUCTION prefix prepended to (query, pos, neg) at train
# and eval time — mirrors ReasonIR's setup where the query is a 2-element list.
# ----------------------------------------------------------------------
QUERY_INSTRUCTION_BY_TASK = {
    "twitter":
        "Retrieve tweets that implicitly express the latent stance described "
        "in the query, without surface mention of the topic.",
    "wildchat":
        "Retrieve Human-AI conversations that exhibit the behavioural failure "
        "mode described in the query.",
    "math":
        "Given an example problem, retrieve other math problems whose "
        "solutions share the same abstract reasoning technique.",
    "writing":
        "Given a prose snippet, retrieve other snippets by the same author "
        "across different topics, based on stylistic fingerprint.",
    "congress":
        "Retrieve the specific Congressional hearing passage matching the "
        "user's lossy recollection of the exchange.",
}

DOC_INSTRUCTION = ""  # blank, mirroring the BRIGHT reproduction script
