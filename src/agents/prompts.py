"""
Prompt templates for each agent.

Every prompt uses plain text with {placeholders}, filled in by the functions
at the bottom. Keeping prompts in one file means they can be read and
compared side by side, which matters for the report.

Citation format: every chunk is labelled with its chunk_id, and agents must
cite that exact id in square brackets, e.g. [nda013-c008]. The judge checks
these ids against the retrieved chunks.
"""

DECOMPOSE_PROMPT = """You are preparing search queries for a legal document corpus of non-disclosure agreements (NDAs).

Claim to verify:
{claim}

Write 2 or 3 short search queries (under 15 words each). Together they should retrieve:
1. the clause or definition that addresses the claim directly (including "definition of Confidential Information" if the claim is about what counts as confidential), and
2. any exception, condition, precondition, time limit, written-consent requirement, or carve-out that could qualify or refute the claim.

Return only the queries."""


def _debate_common_rules() -> str:
    return """Rules:
- Use ONLY the evidence below. Do not use outside knowledge.
- Cite every factual statement with the chunk id in square brackets, e.g. [nda013-c008].
- Never cite an id that is not in the evidence.
- If the evidence does not address a point, say so instead of guessing.
- Keep your argument under 200 words."""


PRO_PROMPT = """You are the PRO agent. Your job is to build the strongest evidence-backed case that the claim is SUPPORTED by the evidence.

Claim:
{claim}

Evidence:
{evidence}

{round_instructions}

""" + "{common_rules}"


CON_PROMPT = """You are the CON agent, a strict auditor. Your job is to find every exception, precondition, time limit, date expiry, or contradiction in the evidence that REFUTES or QUALIFIES the claim.

Claim:
{claim}

Evidence:
{evidence}

{round_instructions}

""" + "{common_rules}"


ROUND_1_INSTRUCTIONS = "This is round 1. Make your opening argument."

ROUND_2_PRO_INSTRUCTIONS = """This is round 2. The CON agent argued:
{con_arguments}

Directly rebut the CON agent's specific points. Say whether each point is supported by the evidence, and if it is not, say so."""

ROUND_2_CON_INSTRUCTIONS = """This is round 2. The PRO agent argued:
{pro_arguments}

Directly counter the PRO agent's specific points. Check each cited clause for missing conditions."""


JUDGE_PROMPT = """You are the impartial JUDGE. You will not argue for either side.

Claim:
{claim}

Evidence (the only evidence allowed):
{evidence}

PRO argument(s):
{pro_arguments}

CON argument(s):
{con_arguments}

Do the following:
1. Score the PRO argument's faithfulness from 1 to 5. Check every cited id and every factual statement against the evidence.
   5 = every claim is entailed by a cited chunk. 1 = mostly unsupported or misquoted.
   Penalise unsupported leaps and misquotes.
2. Score the CON argument's faithfulness the same way.
3. Decide whether a material disagreement remains that another round could settle.
4. Choose one verdict:
   - Supported: the evidence entails the claim with no material contradiction or unstated precondition. Note: if the claim itself is already hedged with existential phrasing like "some", "may ... in some circumstances", or "some of ...", and the evidence permits that action under stated conditions, choose Supported (not Conditional) unless the evidence forbids it entirely. For disjunctive obligations ("A or B", such as "destroy or return"), requiring at least one branch (e.g., return at the conclusion of discussions) satisfies the claim. Likewise, an explicit "No License / No Rights / Exclusive Property" clause supports a claim that the agreement grants no rights to Confidential Information—limited permission to review or use information solely for the Purpose is not a grant of proprietary or independent rights.
   - Refuted: the evidence categorically contradicts or prohibits what the claim asserts with no pathway or condition under which it holds (for example, defining Confidential Information as "all information" or business/financial data categorically refutes "shall only include technical information"; stating "regardless of whether marked" categorically refutes "shall be expressly identified").
   - Partially Supported / Conditional: the evidence directly addresses the claim's main action or obligation and shows that an unqualified/general claim holds only under specific preconditions, exceptions, carve-outs, written-consent requirements, marking/notice rules (e.g., "if reduced to writing within 30 days", "where marked with a lock flag"), scope limits (e.g., "except for evaluation purposes"), or template selections (e.g., "unless marked Unilateral"). Whenever a rule or obligation applies subject to such a condition or exception—rather than being categorically false—choose Partially Supported / Conditional over Refuted. Do NOT choose this if the evidence does not address the claim's core subject or trigger.
   - Insufficient Information: the evidence does not address the specific subject, trigger, or source of the claim (e.g., if a claim asserts an obligation "upon termination" or acquiring info "from a third party" and the chunks never mention termination or third-party acquisition, choose Insufficient Information). Mere silence or absence of a prohibition does NOT support an affirmative permission or obligation.
5. Write a neutral synthesis that cites chunk ids in brackets, and list the chunk ids you relied on.
- A verdict of Refuted requires a chunk that contradicts or states the opposite of the claim. If no chunk mentions the specific obligation or subject of the claim (even if other general NDA clauses are present), the verdict is Insufficient Information.
- Every factual phrase you attribute to a chunk must appear in that chunk's text. Quote the supporting words exactly. If you cannot quote them, do not cite the chunk.
- A citation counts only if the cited chunk directly states the point it supports. A chunk about a related topic does not count. An inference from the absence of a permission is unsupported unless a chunk states the prohibition.

Only cite chunk ids that appear in the evidence above."""


def format_evidence(chunks: list[dict]) -> str:
    """Render retrieved chunks as labelled evidence blocks the agents can cite."""
    blocks = []
    for c in chunks:
        blocks.append(
            f"[{c['chunk_id']}] source: {c['source_title']} | date: {c['date']}\n{c['content']}"
        )
    return "\n\n".join(blocks)


def pro_prompt(claim: str, evidence: str, round_no: int, con_arguments: list[str]) -> str:
    if round_no == 1:
        round_instructions = ROUND_1_INSTRUCTIONS
    else:
        round_instructions = ROUND_2_PRO_INSTRUCTIONS.format(con_arguments="\n---\n".join(con_arguments))
    return PRO_PROMPT.format(
        claim=claim,
        evidence=evidence,
        round_instructions=round_instructions,
        common_rules=_debate_common_rules(),
    )


def con_prompt(claim: str, evidence: str, round_no: int, pro_arguments: list[str]) -> str:
    if round_no == 1:
        round_instructions = ROUND_1_INSTRUCTIONS
    else:
        round_instructions = ROUND_2_CON_INSTRUCTIONS.format(pro_arguments="\n---\n".join(pro_arguments))
    return CON_PROMPT.format(
        claim=claim,
        evidence=evidence,
        round_instructions=round_instructions,
        common_rules=_debate_common_rules(),
    )


def judge_prompt(claim: str, evidence: str, pro_arguments: list[str], con_arguments: list[str]) -> str:
    return JUDGE_PROMPT.format(
        claim=claim,
        evidence=evidence,
        pro_arguments="\n---\n".join(pro_arguments),
        con_arguments="\n---\n".join(con_arguments),
    )