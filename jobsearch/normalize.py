"""Title and skill normalisation.

Real job postings have messy titles ("Sr. SW Eng", "software engineer III",
"Senior Software Engineer - Backend") and free-text skill lists. Normalising
them gives BM25 clean tokens, dedup a stable key, and the eval set coherent
label groups.
"""
from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------- titles

# Common title aliases -> canonical form. Deliberately small and transparent;
# a full ESCO/O*NET mapper is overkill for a retrieval demo.
TITLE_ALIASES: dict[str, str] = {
    "sw": "software", "swe": "software engineer", "sde": "software engineer",
    "dev": "developer", "eng": "engineer", "mgr": "manager",
    "sr": "senior", "snr": "senior", "jr": "junior", "jr.": "junior",
    "principal": "principal", "staff": "staff", "lead": "lead",
    "hr": "human resources", "qa": "qa", "ml": "machine learning",
    "ai": "artificial intelligence", "pm": "product manager",
    "product manager": "product manager", "project manager": "project manager",
    "ui": "ui", "ux": "ux", "cs": "customer service",
    "cta": "customer service", "cpa": "accountant", "rn": "registered nurse",
    "devops": "devops", "sre": "sre", "dba": "database administrator",
    "seo": "seo", "pr": "public relations", "coo": "chief operating officer",
    "ceo": "chief executive officer", "cto": "chief technology officer",
    "cfo": "chief financial officer", "vp": "vice president",
    "svp": "senior vice president", "evp": "executive vice president",
    "gm": "general manager", "md": "medical doctor",
}

_SENIORITY = {"senior", "snr", "staff", "principal", "lead", "sr", "iii", "iv", "v"}
_JUNIOR = {"junior", "jr", "entry", "associate", "i", "ii"}
# tokens that carry meaning in almost every title - kept for the normalised form
_STOP = {"a", "an", "the", "of", "in", "at", "for", "with", "-", "/", "&"}


def _basic_clean(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text or ""))
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'")
    text = re.sub(r"\s+", " ", text)
    return text.strip(" ,;|:-–—/\\").strip()


def normalise_title(raw: str) -> tuple[str, str, str]:
    """Return (normalised_title, seniority, family).

    normalised_title: lowercase, alias-expanded, dedup-friendly ("senior software engineer")
    seniority: "senior" | "junior" | "mid" (bucketed)
    family: coarse job family ("software engineer", "data", "design", ...)
    """
    title = _basic_clean(raw).lower()
    if not title:
        return "", "mid", ""

    # split off parentheticals/locations: "Sales Manager (Chicago)" -> "sales manager"
    title = re.sub(r"\((.*?)\)", " ", title)
    # keep hyphen as separator: "full-stack" -> "full stack"
    title = title.replace("-", " ")
    # drop trailing codes like " III", " I", " - NYC"
    tokens = [t.strip(".·") for t in title.split()]
    tokens = [t for t in tokens if t and t not in _STOP]

    # expand known abbreviations token by token
    expanded = [TITLE_ALIASES.get(t, t) for t in tokens]
    text = " ".join(expanded)

    # seniority bucket
    seniority = "mid"
    if any(s in expanded for s in _SENIORITY):
        seniority = "senior"
    elif any(s in _expanded_junior(expanded) for s in _JUNIOR):
        seniority = "junior"
    # roman numerals dropped earlier? no - they were kept; handle here
    if re.search(r"\b(iii|iv|v)\b", text):
        seniority = "senior"
    elif re.search(r"\b(i|ii)\b", text):
        seniority = "junior"

    # strip pure location/suffix noise at the end
    noise = re.split(r"\b(at|in|near|–|—)\b", text)[0].strip()

    return (noise or text), seniority, _family(noise or text)


def _expanded_junior(expanded):
    return expanded


_FAMILIES = [
    ("software engineer", ("software engineer", "software developer", "full stack", "backend", "frontend", "back end", "front end")),
    ("data", ("data scientist", "data analyst", "data engineer", "analytics", "machine learning", "ml engineer", "ai engineer", "statistician")),
    ("product", ("product manager", "product owner", "program manager", "project manager")),
    ("design", ("designer", "ux", "ui", "graphic")),
    ("marketing", ("marketing", "seo", "brand", "content", "social media", "public relations")),
    ("sales", ("sales", "account executive", "account manager", "business development", "bd manager")),
    ("human resources", ("human resources", "recruiter", "talent", "people ops")),
    ("finance", ("finance", "accountant", "accounting", "financial analyst", "controller", "audit")),
    ("healthcare", ("nurse", "physician", "medical", "clinical", "pharmacy", "therapist", "health")),
    ("customer service", ("customer service", "support", "call center", "customer success")),
    ("operations", ("operations", "supply chain", "logistics", "warehouse", "plant manager", "manufacturing")),
    ("education", ("teacher", "professor", "instructor", "tutor", "education")),
    ("legal", ("attorney", "lawyer", "paralegal", "legal", "counsel")),
    ("devops", ("devops", "sre", "site reliability", "infrastructure engineer", "cloud engineer")),
    ("security", ("security engineer", "cybersecurity", "information security", "penetration tester")),
    ("qa", ("quality assurance", "qa engineer", "test engineer", "sdet")),
    ("management", ("general manager", "director", "head of", "vice president", "chief")),
]


def _family(title: str) -> str:
    for fam, kws in _FAMILIES:
        if any(k in title for k in kws):
            return fam
    return "other"


# ---------------------------------------------------------------- skills

# canonical skill vocabulary: (regex pattern, canonical name). Order matters:
# more specific patterns first.
_SKILL_PATTERNS: list[tuple[str, str]] = [
    (r"\bpython\b", "Python"), (r"\bjava\b(?!script)", "Java"),
    (r"\bjavascript\b|\bjs\b(?!\w)", "JavaScript"), (r"\btypescript\b", "TypeScript"),
    (r"\bc\+\+\b", "C++"), (r"\bc#\b", "C#"), (r"\bgo(golang)?\b", "Go"),
    (r"\brust\b", "Rust"), (r"\bphp\b", "PHP"), (r"\bruby\b", "Ruby"),
    (r"\bswift\b", "Swift"), (r"\bkotlin\b", "Kotlin"),
    (r"\bsql\b", "SQL"), (r"\bmysql\b", "SQL"), (r"\bpostgres(?:ql)?\b", "PostgreSQL"),
    (r"\bmongodb\b", "MongoDB"), (r"\bredis\b", "Redis"),
    (r"\breact\b", "React"), (r"\bangular\b", "Angular"), (r"\bvue(?:\.?js)?\b", "Vue.js"),
    (r"\bnode(?:\.?js)?\b", "Node.js"), (r"\bnext(?:\.?js)?\b", "Next.js"),
    (r"\bdjango\b", "Django"), (r"\bflask\b", "Flask"),
    (r"\bspring\b", "Spring"), (r"\b\.net\b", ".NET"),
    (r"\baws\b|amazon web services", "AWS"), (r"\bazure\b", "Azure"),
    (r"\bgcp\b|google cloud", "GCP"),
    (r"\bdocker\b", "Docker"), (r"\bkubernetes\b|\bk8s\b", "Kubernetes"),
    (r"\bterraform\b", "Terraform"), (r"\bjenkins\b", "Jenkins"),
    (r"\bci/cd\b", "CI/CD"), (r"\bgit\b(?!\w)", "Git"),
    (r"\bmachine learning\b|\bml\b(?!\w)", "Machine Learning"),
    (r"\bdeep learning\b", "Deep Learning"), (r"\bnlp\b|natural language", "NLP"),
    (r"\bpytorch\b", "PyTorch"), (r"\btensorflow\b", "TensorFlow"),
    (r"\bllm\b|large language model", "LLMs"),
    (r"\bdata science\b", "Data Science"), (r"\bdata engineering\b", "Data Engineering"),
    (r"\bpandas\b", "pandas"), (r"\bspark\b", "Spark"), (r"\bairflow\b", "Airflow"),
    (r"\btableau\b", "Tableau"), (r"\bpower ?bi\b", "Power BI"),
    (r"\bexcel\b", "Excel"), (r"\bpowerpoint\b", "PowerPoint"),
    (r"\bfigma\b", "Figma"), (r"\bsketch\b", "Sketch"), (r"\bphotoshop\b", "Photoshop"),
    (r"\bexcel\b", "Excel"),
    (r"\bcommunication skills?\b", "Communication"), (r"\bleadership\b", "Leadership"),
    (r"\bproject management\b", "Project Management"),
    (r"\bagile\b|scrum", "Agile/Scrum"), (r"\bsaas\b", "SaaS"),
    (r"\bb2b\b", "B2B"), (r"\bcrm\b|salesforce", "Salesforce/CRM"),
    (r"\bseo\b", "SEO"), (r"\bsem\b", "SEM"),
    (r"\bnegotiation\b", "Negotiation"), (r"\baccounting\b", "Accounting"),
    (r"\bgaap\b", "GAAP"), (r"\bquickbooks\b", "QuickBooks"),
    (r"\bnursing\b", "Nursing"), (r"\bpatient care\b", "Patient Care"),
    (r"\bexcel\b", "Excel"),
]


def normalise_skills(raw: str) -> list[str]:
    """Extract a canonical skill list from free text (skills_desc etc.)."""
    if not raw:
        return []
    text = str(raw).lower()
    found: list[str] = []
    for pat, name in _SKILL_PATTERNS:
        if re.search(pat, text) and name not in found:
            found.append(name)
    return found[:20]
