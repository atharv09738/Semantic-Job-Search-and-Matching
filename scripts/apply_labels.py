"""Apply the human-reviewed labels for the 50 eval queries -> eval/qrels.json.

Labelling policy (applied consistently across all 50 queries):
  RELEVANT = the posting's role matches the searched role (or is a close
  adjacent variant, e.g. Territory Sales Manager for "sales representative
  territory"), AND no explicit query constraint is violated (seniority,
  location, work type). Skill-only matches without a role match are NOT
  relevant (an AWS DevOps role is not a "software engineer" result).

This file documents the final human decisions after the assisted-labelling
proposals; the interactive path is scripts/label_queries.py -> review mode.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# query -> relevant doc_ids (reviewed by hand from the candidate pools)
QRELS: dict[str, list[int]] = {
    "software engineer with Python and AWS experience": [1240, 2236, 6685],
    "senior data scientist machine learning NLP": [1582, 2321, 3392, 5166, 7057, 8392, 9505, 9951, 10288, 11557],
    "frontend developer React TypeScript": [1865, 2487, 4566, 5587, 6349, 7115, 7964, 10234],
    "backend engineer Go Kubernetes cloud infrastructure": [32, 758, 7942, 854, 3336, 4408, 6184, 6685, 9374],
    "full stack developer Node.js and React": [2694, 4690, 4729, 5137, 7010, 7964, 9218, 10305, 11878],
    "data engineer Spark Airflow pipelines": [1097, 1228, 1439, 1860, 2066, 3149, 3215, 6817, 8003, 9626],
    "mobile developer iOS Swift": [816, 1732, 3494, 4816, 7074, 8852, 9207, 10684],
    "mobile developer Android Kotlin": [448, 690, 852, 2212, 4769, 8852, 9207, 10329, 10571],
    "devops engineer CI/CD Terraform AWS": [758, 854, 3669, 5060, 6184, 6685, 6734, 6813, 9285],
    "site reliability engineer large-scale systems": [10173, 11209, 1288, 6213, 6287, 6645, 7007, 7464],
    "product manager SaaS experience": [6030, 9346],
    "project manager construction": [2659, 2997, 4889, 7160, 7625, 8547, 9883],
    "UX designer portfolio required": [312, 3765, 7579, 7794, 9220, 10419, 11796],
    "graphic designer creative agency": [541, 8928, 2206, 2456, 3316, 3759, 3804, 4246, 11630, 11659],
    "marketing manager digital campaigns": [212, 9680, 5481, 5776, 6481, 10739, 10779, 11026, 11396],
    "social media manager content creation": [2610, 2707, 5917, 6102, 7347, 7777, 9015, 11597, 2336],
    "sales representative territory": [1, 404, 627, 1110, 3690, 5995, 8853, 11230, 11672, 7982],
    "account executive B2B software sales": [748, 1844, 1934, 2917, 3567, 9499, 11222, 11716, 11762],
    "customer service representative call center": [1700, 2921, 3534, 4399, 5930, 7383, 9355, 9771, 9790, 10917],
    "recruiter technical hiring": [2241, 5185, 5944, 6253, 6763, 8641, 9032, 10102, 11180, 11612],
    "HR business partner employee relations": [974, 957, 1041, 11411, 11846, 2554, 2739, 3477, 4681, 9260],
    "financial analyst FP&A modeling": [392, 2541, 2896, 3031, 3452, 4006, 6527, 8634, 10778, 10916],
    "accountant tax season CPA": [2090, 4169, 6053, 6455, 8004, 8387, 9011, 9022, 9594, 11473],
    "registered nurse hospital ICU": [1891, 2014, 3236, 3328, 4137, 4899, 5642, 9527, 11570, 11598],
    "physical therapist outpatient clinic": [1514, 2941, 3711, 6767, 8093, 10459, 11021, 11098],
    "pharmacy technician retail": [939, 1424, 3058, 3602, 4635, 5106, 7605, 9538, 11255, 11881],
    "teacher elementary school": [4946, 7981, 895, 1083, 3107, 7078, 8401, 9741, 11291, 11746],
    "paralegal litigation support": [26, 3281, 5403, 5472, 6263, 6528, 6649, 8587, 9108, 10771],
    "attorney corporate law firm": [166, 1093, 2865, 4084, 4789, 5445, 6916, 7969, 10055],
    "operations manager supply chain logistics": [2327, 5824, 5922, 7382, 7833, 7991, 11161],
    "warehouse associate forklift certified": [2863, 3041, 5568, 7444, 7858, 8564, 9330, 10206, 10383, 10711],
    "electrical engineer power systems": [1430, 2980, 4994, 6953, 7589, 8271, 9008, 9275, 10426],
    "mechanical engineer CAD design": [2626, 2993, 3539, 4990, 5751, 5763, 8683, 9645, 10879, 7669],
    "quality assurance engineer software testing": [342, 1055, 1248, 4547, 4744, 5084, 6094, 6749, 8558, 9497],
    "security engineer cybersecurity SOC": [10026, 1038, 1660, 4206, 5556, 5861, 6807, 9144, 5336, 11889],
    "machine learning engineer recommendation systems": [322, 995, 1147, 2162, 2790, 7985, 8307, 11557, 11564, 9951],
    "database administrator PostgreSQL": [1941, 2194, 2204, 3290, 3719, 5443, 6335, 7639],
    "business analyst requirements gathering": [279, 7268, 8429, 9439, 10101, 10513, 11493, 11904, 4337, 5705],
    "executive assistant CEO scheduling": [694, 760, 10578, 1698, 2246, 2688, 3648, 3737, 6354, 6459],
    "office administrator receptionist front desk": [1484, 1923, 2829, 4313, 4401, 5771, 7599, 8697, 10708, 11535],
    "chef restaurant kitchen": [2049, 2650, 3920, 4514, 5647, 7134, 7604, 8817, 9712, 10007],
    "remote junior software engineer entry level": [461, 867, 6058, 8529, 11820],
    "remote data analyst work from home": [61, 2584, 8717, 9738, 10141, 11239],
    "senior marketing director leadership": [1072, 3643, 11396, 11657, 1770],
    "entry level graphic designer no experience": [2206, 2456, 3064, 3316, 3804, 4246, 541, 8928],
    "part time bookkeeper small business": [549, 2113, 4941, 5253, 7269, 7273, 7774, 11614],
    "jobs in New York financial services": [2963, 4286, 5653, 7790, 10375, 10764],
    "jobs in San Francisco Bay Area tech": [1458, 3247, 5312, 10681],
    "hybrid work policy product designer": [5069, 812, 3316, 5209, 5337, 10419, 11059],
    "weekend bartender hospitality": [483, 1513, 1970, 4887, 4788, 5292, 5311, 6536, 9025],
}

if __name__ == "__main__":
    assert len(QRELS) == 50, f"expected 50 queries, got {len(QRELS)}"
    out = ROOT / "eval" / "qrels.json"
    json.dump(QRELS, open(out, "w"), indent=2)
    n_rel = sum(len(v) for v in QRELS.values())
    print(f"[qrels] 50 queries, {n_rel} relevant labels total -> {out}")
