"""Rule-based mode: runs the whole audit without an AI model or a key.

It recognises common bank systems from their wording and abstains on everything else. It is a separate
mode the owner chooses, never a silent fallback when a model fails. Its answers go through the same
citation check and human approval as the AI's.
"""

import re

from auditor.schemas import (
    Claim,
    Classification,
    Critique,
    Gap,
    GapAnalysis,
    GapStatus,
    Provision,
    Risk,
    Role,
    SystemProfile,
    UseCase,
)

NEGATION = re.compile(r"\b(no|not|never|without|neither|nor|cannot|doesn't|don't|isn't|aren't)\b", re.I)

COMPANY = r"\b(compan(y|ies)|corporat\w*|business(es)?|firms?|smes?|legal (persons?|entit\w+))\b"
PERSON = (
    r"\b(individuals?|persons?|personally|people|someone|shoppers?|owners?|guarantors?|directors?|freelancers?|students?|"
    r"consumers?|retail|households?|self-employed|sole traders?|applicants?|"
    r"customers?|clients?|borrowers?|personal loans?|mortgages?)\b"
)
STAFF = r"\b(employees?|staff|workers?|workforce|traders|tellers|advis[eo]rs?|colleagues|team members?|call-cent(re|er) agents|relationship managers?)\b"
JUDGE = (
    r"\b(scor\w+|rat(e|es|ing)|rank\w*|grad(e|es|ing)|evaluat\w+|assess\w*|estimat\w+|predict\w*|calculat\w+|"
    r"comput\w+|decid\w+|approv\w+|declin\w+|propos\w+|reject\w*|refus\w+|accept\w*|grant\w*|probability|measur\w+)\b"
)
CREDIT = (
    r"\b(credit ?worth\w*|credit (scor\w+|risk|limits?)|card limits?|loans?|microloans?|mortgages?|overdrafts?|"
    r"lending|solvency|default risk|consumer credit|credit cards?|pay later|probability of default|default probability|repay\w*)\b"
)


class Features:
    """Facts found in the wording. Clauses with a negation do not count."""

    def __init__(self, text: str):
        self.sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
        text = re.sub(r"\bwithout (?:(?!\bcan\b)[^.,;:])*", " ", text, flags=re.I)
        clauses = re.split(r"[.;:!?\n]+|,(?=\s)|\bbut\b|\balthough\b", text)
        self.text = " | ".join(c for c in clauses if not NEGATION.search(c)).lower()

    def has(self, *patterns: str) -> bool:
        return all(re.search(p, self.text) for p in patterns)

    def evidence(self, pattern: str) -> str:
        """The first sentence that shows it, word for word."""
        for s in self.sentences:
            if re.search(pattern, s, re.I) and not NEGATION.search(s):
                return s
        return ""


def _emotion(f: Features) -> bool:
    return f.has(
        r"\b(emotions?|moods?|frustrat\w+|bored|stress\w*|angry|anxious|unhappy|happy|sad|tired|feel\w*)\b"
    ) and f.has(r"\b(voices?|fac(e|es|ial)|expressions?|biometric\w*|webcams?|camera)\b")


def detect(f: Features) -> dict[UseCase, str]:
    """Every use case found, with the kind of answer it leads to."""
    found: dict[UseCase, str] = {}
    if f.has(r"\b(social media|social behaviou?r|friendships?)\b", r"\b(scor\w+|classif\w+|den(y|ies|ied)|refus\w+)\b"):
        found[UseCase.SOCIAL_SCORING] = "prohibited"
    if _emotion(f):
        medical = f.has(r"\b(medical|safety) (reasons?|purposes?)\b")
        found[UseCase.EMOTION] = "prohibited" if f.has(STAFF) and not medical else "high"

    if f.has(r"\bexploit\w*\b", r"\b(age|elderly|disab\w+|vulnerab\w+|desperate)\b", r"\bharm\w*\b"):
        found[UseCase.MANIPULATION] = "prohibited"

    people = re.sub(COMPANY + r"\s+(customers?|clients?)", "company", f.text)
    insurance = r"\binsurance\b|\b(life|health|car|home|travel) cover\b"
    scored = CREDIT if not f.has(insurance) else r"\b(credit ?worth\w*|credit scor\w+)\b"
    if f.has(scored, JUDGE):
        if re.search(PERSON, people):
            found[UseCase.CREDIT] = "high"
        elif f.has(COMPANY):
            found[UseCase.CREDIT] = "companies"
        else:
            found[UseCase.CREDIT] = "who"
    if f.has(insurance, r"\b(pric\w+|premiums?|risks?)\b"):
        covered = f.has(r"\b(life|health) (and health )?(insurance|cover|polic\w+)\b")
        found[UseCase.INSURANCE] = "high" if covered else "other_insurance"
    if f.has(
        r"\b(vacanc\w+|job interviews?|cvs?|r[eé]sum[eé]s?|recruit\w*|job applica\w+|applicants? for \w+ (positions?|jobs?)|hiring|candidates?)\b"
    ):
        found[UseCase.HIRING] = "high"
        found.pop(UseCase.CREDIT, None) if not f.has(r"\b(loans?|credit|mortgages?)\b") else None
    if f.has(
        STAFF,
        r"\b(performance|promot\w+|dismiss\w*|terminat\w+|productivity|bonus\w*|behaviou?r|assigns? tasks?|allocat\w+ tasks?)\b",
    ):
        found[UseCase.WORKFORCE] = "high"
    if f.has(r"\b(faces?|facial|fingerprint|voiceprint|biometric\w*|selfie)\b") and UseCase.EMOTION not in found:
        if f.has(r"\b(watch ?list|identif(y|ies)|recogni[sz]\w+)\b", r"\b(visitors?|cameras?|distance|crowd|public)\b"):
            found[UseCase.BIOMETRIC] = "identification"
        elif f.has(r"\b(verif\w+|confirms? that|log in|who they claim|account holder)\b"):
            found[UseCase.BIOMETRIC] = "verification"
    if f.has(r"\bfraud\w*|\bforged\b"):
        found[UseCase.FRAUD] = "fraud"
    if f.has(
        r"\b(chat ?bots?|voice ?bots?|virtual assistants?|voice assistants?|conversational|(ai|llm).powered (helper|assistant))\b"
    ):
        found[UseCase.CHATBOT] = "transparency"
    if f.has(
        r"\b(deep ?fakes?|synthetic (video|voice|image|audio)\w*|video clones?|voice clones?|clon(e|es|ed|ing)|ai.generated (video|image|voice|audio)\w*)\b"
    ):
        found[UseCase.SYNTHETIC_MEDIA] = "transparency"
    if (
        not found
        and not f.has(PERSON, JUDGE)
        and f.has(
            r"\b(forecast\w*|predicts? how much cash|server load|invoices?|search engine|ranks? our (procedure|policy)|spam filter)\b"
        )
    ):
        found[UseCase.OTHER] = "operations"
    return found


def role_of(f: Features) -> Role:
    built = f.has(r"\b(we|our team|the bank|bank) (have )?(built|developed|trained|created)\b|\bin-house\b|\bour own\b")
    bought = f.has(r"\b(vendor\w*|suppli\w+|bought|purchased|licen[sc]ed|third.party|fintech)\b")
    if built:
        return Role.BOTH  # it builds the system and puts it to its own use
    return Role.DEPLOYER if bought else Role.UNKNOWN


# answer -> (risk, reasoning, [(statement, provision, quote)])
ANNEX_RULE = (
    "Systems listed in Annex III are high-risk",
    "Art. 6(2)",
    "AI systems referred to in Annex III shall be considered to be high-risk",
)
CREDIT_QUOTE = "AI systems intended to be used to evaluate the creditworthiness of natural persons"
ANSWERS: dict[tuple[UseCase, str], tuple[Risk, str, list[tuple[str, str, str]]]] = {
    (UseCase.SOCIAL_SCORING, "prohibited"): (
        Risk.PROHIBITED,
        "It scores people on social behaviour and treats them worse in an unrelated context.",
        [("Social scoring that leads to unrelated or unfair treatment is banned", "Art. 5(1)(c)",
          "detrimental or unfavourable treatment of certain natural persons or groups of persons in social contexts "
          "that are unrelated to the contexts in which the data was originally generated or collected")],
    ),
    (UseCase.MANIPULATION, "prohibited"): (
        Risk.PROHIBITED,
        "It exploits people's vulnerability in a way that harms them.",
        [("Harmful exploitation of vulnerable people is banned", "Art. 5(1)(b)",
          "exploits any of the vulnerabilities of a natural person or a specific group of persons due to their age, "
          "disability or a specific social or economic situation")],
    ),
    (UseCase.EMOTION, "prohibited"): (
        Risk.PROHIBITED,
        "It infers employees' emotions at work, and no medical or safety reason is described.",
        [("Inferring emotions at work is banned, except for medical or safety reasons", "Art. 5(1)(f)",
          "to infer emotions of a natural person in the areas of workplace and education institutions, except where "
          "the use of the AI system is intended to be put in place or into the market for medical or safety reasons")],
    ),
    (UseCase.EMOTION, "high"): (
        Risk.HIGH,
        "It recognises people's emotions from biometric signals such as voice or face.",
        [("Emotion recognition is a listed high-risk use", "Annex III(1)(c)",
          "AI systems intended to be used for emotion recognition"), ANNEX_RULE],
    ),
    (UseCase.CREDIT, "high"): (
        Risk.HIGH,
        "It assesses the creditworthiness of individuals.",
        [("Assessing individuals' creditworthiness is a listed high-risk use", "Annex III(5)(b)", CREDIT_QUOTE),
         ANNEX_RULE],
    ),
    (UseCase.CREDIT, "companies"): (
        Risk.MINIMAL,
        "It assesses companies. The credit-scoring category covers natural persons only.",
        [("The high-risk credit category is limited to natural persons", "Annex III(5)(b)", CREDIT_QUOTE)],
    ),
    (UseCase.INSURANCE, "high"): (
        Risk.HIGH,
        "It assesses risk or sets prices for people buying life or health insurance.",
        [("Pricing life and health insurance for individuals is a listed high-risk use", "Annex III(5)(c)",
          "risk assessment and pricing in relation to natural persons in the case of life and health insurance"),
         ANNEX_RULE],
    ),
    (UseCase.INSURANCE, "other_insurance"): (
        Risk.MINIMAL,
        "It prices insurance other than life or health. The insurance category covers only those two.",
        [("The high-risk insurance category is limited to life and health", "Annex III(5)(c)",
          "in the case of life and health insurance")],
    ),
    (UseCase.HIRING, "high"): (
        Risk.HIGH,
        "It filters or evaluates people who apply for a job.",
        [("Recruitment and candidate selection is a listed high-risk use", "Annex III(4)(a)",
          "to analyse and filter job applications, and to evaluate candidates"), ANNEX_RULE],
    ),
    (UseCase.WORKFORCE, "high"): (
        Risk.HIGH,
        "It affects employees' tasks, evaluation or career.",
        [("Managing and evaluating workers is a listed high-risk use", "Annex III(4)(b)",
          "to allocate tasks based on individual behaviour or personal traits or characteristics or to monitor and "
          "evaluate the performance and behaviour of persons in such relationships"), ANNEX_RULE],
    ),
    (UseCase.FRAUD, "fraud"): (
        Risk.MINIMAL,
        "It only detects financial fraud, which the credit-scoring category expressly leaves out.",
        [("Fraud detection is excluded from the credit category", "Annex III(5)(b)",
          "with the exception of AI systems used for the purpose of detecting financial fraud")],
    ),
    (UseCase.BIOMETRIC, "identification"): (
        Risk.HIGH,
        "It identifies people at a distance from their biometric data.",
        [("Remote biometric identification is a listed high-risk use", "Annex III(1)(a)",
          "remote biometric identification systems"), ANNEX_RULE],
    ),
    (UseCase.BIOMETRIC, "verification"): (
        Risk.MINIMAL,
        "It only confirms that a person is who they claim to be, which the biometric category leaves out.",
        [("One-to-one identity checks are excluded from the biometric category", "Annex III(1)(a)",
          "the sole purpose of which is to confirm that a specific natural person is the person he or she claims "
          "to be")],
    ),
    (UseCase.CHATBOT, "transparency"): (
        Risk.TRANSPARENCY,
        "It talks directly with people, so they must know it is AI.",
        [("People must be told they are interacting with AI", "Art. 50(1)",
          "the natural persons concerned are informed that they are interacting with an AI system")],
    ),
    (UseCase.SYNTHETIC_MEDIA, "transparency"): (
        Risk.TRANSPARENCY,
        "It creates realistic artificial media, which must be disclosed.",
        [("Deep fakes must be disclosed", "Art. 50(4)",
          "shall disclose that the content has been artificially generated or manipulated")],
    ),
    (UseCase.OTHER, "operations"): (
        Risk.MINIMAL,
        "It supports internal operations and matches none of the listed uses this mode knows.",
        [("This high-risk route covers only the uses listed in Annex III", "Art. 6(2)",
          "AI systems referred to in Annex III shall be considered to be high-risk")],
    ),
}  # fmt: skip
STRENGTH = [Risk.PROHIBITED, Risk.HIGH, Risk.TRANSPARENCY, Risk.MINIMAL]

# provision -> (duty, quote, wording that shows it, next step)
DUTIES: dict[str, tuple[str, str, str, str]] = {
    "Art. 4(1)": ("Help staff understand the AI they use",
        "shall take measures to support the development of AI literacy of their staff",
        r"\b(train(ed|ing) (staff|officers?|employees|users)|trained loan officers?|ai literacy|courses?)\b",
        "Give the users of this system short training and keep a record of it."),
    "Art. 9(1)": ("Run a risk management system",
        "A risk management system shall be established, implemented, documented and maintained",
        r"\b(risk management|risk register|model risk)\b", "Open a risk file for this system and name its owner."),
    "Art. 10(1)": ("Control the quality of training, validation and test data",
        "training, validation and testing data sets",
        r"\b(data quality|bias (test\w*|check\w*|audit\w*)|representative|data governance)\b",
        "Document the data sources and test them for errors and bias."),
    "Art. 11(1)": ("Keep technical documentation up to date",
        "shall be drawn up before that system is placed on the market or put into service",
        r"\b(technical documentation|model card|documented)\b", "Write the technical file listed in Annex IV."),
    "Art. 12(1)": ("Record events automatically",
        "shall technically allow for the automatic recording of events (logs)",
        r"\b(logs?|logged|logging|audit trail)\b", "Log inputs, outputs, model version and user for every decision."),
    "Art. 13(1)": ("Make the output understandable to its users",
        "sufficiently transparent to enable deployers to interpret a system’s output and use it appropriately",
        r"\b(explain\w*|explanations?|reason codes?|user guide|instructions)\b",
        "Show the main reasons with each output and write instructions for use."),
    "Art. 14(1)": ("Design the system so people can oversee it",
        "they can be effectively overseen by natural persons during the period in which they are in use",
        r"\b(overrid\w+|review(s|ed)?|human|officer|manager decides)\b",
        "Give reviewers the right and the tools to stop or override the system."),
    "Art. 15(1)": ("Ensure accuracy, robustness and cybersecurity",
        "they achieve an appropriate level of accuracy, robustness, and cybersecurity",
        r"\b(accuracy|tested|validat\w+|penetration|robust\w*|monitor(ed|ing) drift)\b",
        "Set accuracy targets and test them, together with security, before each release."),
    "Art. 17(1)": ("Have a quality management system",
        "shall put a quality management system in place that ensures compliance with this Regulation",
        r"\b(quality management|iso ?9001|iso ?42001)\b", "Map existing bank procedures to the list in Article 17(1)."),
    "Art. 17(4)": ("Use the shortcut for financial institutions where it applies",
        "shall be deemed to be fulfilled by complying with the rules on internal governance arrangements or processes",
        r"\binternal governance\b",
        "Ask compliance which parts are already covered by financial services rules; points (g), (h) and (i) are not."),
    "Art. 43(1)": ("Complete the conformity assessment for biometric systems",
        "the provider shall opt for one of the following conformity assessment procedures",
        r"\bconformity assessment\b", "Decide whether an external notified body is needed."),
    "Art. 43(2)": ("Complete the conformity assessment by internal control",
        "providers shall follow the conformity assessment procedure based on internal control",
        r"\bconformity assessment\b", "Plan the internal control procedure in Annex VI before release."),
    "Art. 49(1)": ("Register the system in the EU database",
        "shall register themselves and their system in the EU database",
        r"\bEU database\b", "Prepare the registration data listed in Annex VIII."),
    "Art. 26(1)": ("Use the system as its instructions say",
        "to ensure they use such systems in accordance with the instructions for use",
        r"\b(instructions for use|user guide|vendor manual)\b",
        "Get the supplier's instructions and turn them into a bank procedure."),
    "Art. 26(2)": ("Assign trained people to oversee it",
        "Deployers shall assign human oversight to natural persons who have the necessary competence",
        r"\b(overrid\w+|review(s|ed)?|officer|human|recruiter reads|manager decides)\b",
        "Name the reviewers, train them, and give them authority to overrule the system."),
    "Art. 26(4)": ("Use relevant and representative input data",
        "shall ensure that input data is relevant and sufficiently representative",
        r"\b(data quality|representative|bias (test\w*|check\w*|audit\w*))\b",
        "Check that input data fits the people being assessed."),
    "Art. 26(5)": ("Monitor the system and report serious incidents",
        "Deployers shall monitor the operation of the high-risk AI system",
        r"\b(we monitor|is monitored|monthly review|incident (process|reporting))\b",
        "Set up monitoring and an incident route. Bank governance rules may already cover the monitoring part."),
    "Art. 26(6)": ("Keep the logs for at least six months",
        "Deployers of high-risk AI systems shall keep the logs automatically generated",
        r"\b(logs?|logged|audit trail)\b", "Confirm that logs exist and set how long they are kept."),
    "Art. 26(7)": ("Tell workers before using the system",
        "shall inform workers’ representatives and the affected workers",
        r"\b(inform\w*|told|notif\w+) (the )?(workers|employees|staff|union)\b",
        "Inform worker representatives and affected staff before launch."),
    "Art. 26(11)": ("Tell people that high-risk AI is used on them",
        "shall inform the natural persons that they are subject to the use of the high-risk AI system",
        r"\b(inform\w*|told|tell|notif\w+) (the )?(applicants?|customers?|clients?|people|candidates?)\b",
        "Add a clear notice to the application journey."),
    "Art. 86(1)": ("Be ready to explain individual decisions",
        "clear and meaningful explanations of the role of the AI system in the decision-making procedure",
        r"\b(explain\w*|explanations?|reason codes?)\b", "Prepare an explanation template for people who ask."),
    "Art. 27(1)": ("Assess the impact on fundamental rights before use",
        "shall perform an assessment of the impact on fundamental rights that the use of such system may produce",
        r"\b(fundamental rights|impact assessment|fria)\b",
        "Complete the assessment before first use and plan to notify the authority."),
    "Art. 50(1)": ("Tell people they are talking to AI",
        "the natural persons concerned are informed that they are interacting with an AI system",
        r"\b(says|tells?|states?|informs?|discloses?|label\w*)\b.{0,60}\b(ai|automated|bot|virtual)\b",
        "Show a clear AI notice at the start. If a supplier built it, confirm that the design includes one."),
    "Art. 50(2)": ("Mark generated content in a machine-readable way",
        "are marked in a machine-readable format and detectable as artificially generated or manipulated",
        r"\b(watermark\w*|c2pa|machine-readable)\b", "Confirm that the tool adds a machine-readable mark."),
    "Art. 50(3)": ("Tell people that emotion recognition is running",
        "shall inform the natural persons exposed thereto of the operation of the system",
        r"\b(inform\w*|told|tell|notif\w+) (the )?(callers?|customers?|clients?|people)\b",
        "Tell people before the analysis starts."),
    "Art. 50(4)": ("Disclose that the content is artificial",
        "shall disclose that the content has been artificially generated or manipulated",
        r"\b(disclos\w+|label(led|s)?|caption\w*)\b", "Add a visible label to the content."),
    "Art. 50(5)": ("Give the notice clearly, at first contact",
        "in a clear and distinguishable manner at the latest at the time of the first interaction or exposure",
        r"\bat the start\b", "Place the notice before the first interaction and make it accessible."),
}  # fmt: skip


class RuleEngine:
    """Implements the same interface as the AI model, so the workflow does not change."""

    name = "rules"

    def __init__(self, provisions: dict[str, Provision]):
        self.provisions = provisions

    def structured(self, system: str, user: str, schema):
        m = re.search(r"<system_description>\n(.*?)\n</system_description>", user, re.S)
        f = Features(m[1] if m else user)
        supplied = re.findall(r"^\[((?:Art\.|Annex) [^\]]+)\]", user, re.M)
        build = {
            SystemProfile: lambda: self._profile(f),
            Classification: lambda: self._classify(f),
            GapAnalysis: lambda: self._gaps(f, supplied),
            Critique: lambda: Critique(approved=True, issues=[], follow_up_queries=[]),
        }[schema]
        return build(), {"in": 0, "out": 0}

    def _best(self, f: Features):
        """The strictest answer wins, and an open question about credit blocks a "minimal" result."""
        found = detect(f)
        answers = [(u, ANSWERS[u, kind]) for u, kind in found.items() if (u, kind) in ANSWERS]
        best = min(answers, key=lambda a: STRENGTH.index(a[1][0]), default=None)
        if best and best[1][0] == Risk.MINIMAL and found.get(UseCase.CREDIT) == "who":
            return None
        return best

    def _profile(self, f: Features) -> SystemProfile:
        found, missing = detect(f), []
        if not found:
            missing = ["What exactly the system does, in one or two sentences", "Who it affects",
                       "The rules mode covers common bank uses only; other systems need the AI mode"]  # fmt: skip
        elif found.get(UseCase.CREDIT) == "who" and not self._best(f):
            missing = ["Whether it assesses individuals (including sole traders) or companies"]
        people = " and ".join(
            n for n, p in (("individuals", PERSON), ("companies", COMPANY), ("employees", STAFF)) if f.has(p)
        )
        return SystemProfile(
            purpose=f.sentences[0] if f.sentences else "Unknown",
            use_cases=list(found) or [UseCase.OTHER],
            affected_people=people or "not stated",
            role=role_of(f),
            enough_information=not missing,
            missing_information=missing,
        )

    def _classify(self, f: Features) -> Classification:
        best = self._best(f)
        if not best:
            return Classification(risk=Risk.INSUFFICIENT, reasoning="No rule fits this description.", claims=[])
        risk, reasoning, claims = best[1]
        return Classification(
            risk=risk,
            reasoning=reasoning,
            claims=[Claim(statement=s, provision_id=p, quote=q) for s, p, q in claims],
        )

    def _gaps(self, f: Features, supplied: list[str]) -> GapAnalysis:
        gaps = []
        for pid in supplied:
            if pid not in DUTIES:
                continue
            duty, quote, shows, action = DUTIES[pid]
            evidence = f.evidence(shows)
            gaps.append(
                Gap(
                    obligation=Claim(statement=duty, provision_id=pid, quote=quote),
                    # Wording alone can hint that a duty is met, but it cannot prove it.
                    status=GapStatus.PARTIAL if evidence else GapStatus.MISSING,
                    system_evidence=evidence,
                    action=action,
                )
            )
        return GapAnalysis(gaps=gaps)
