from __future__ import annotations
import json
import os
import time
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from prompts1 import (
    SYSTEM_BASE,
    JD_ANALYZER,
    RESUME_PARSER,
    GAP_MATCHER,
    BULLET_REWRITER,
    ATS_FORMATTER,
    EVALUATOR,
)

load_dotenv()


# ---------------------------
# Helpers: normalization + truncation
# ---------------------------
def _to_list(x: Any) -> List[Any]:
    """Convert dict-> [dict], None -> [], list->list. Helps LLM schema drift."""
    if x is None:
        return []
    if isinstance(x, list):
        return x
    if isinstance(x, dict):
        return [x]
    return []


def normalize_resume_out(out: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize LLM output to match ResumeStructured:
    - experience/education/projects must be lists
    - certifications must be list[str]
    - avoid accidental nested shapes
    """
    out = dict(out or {})

    out["experience"] = _to_list(out.get("experience"))
    out["education"] = _to_list(out.get("education"))
    out["projects"] = _to_list(out.get("projects"))

    certs = out.get("certifications")
    if certs is None:
        out["certifications"] = []
    elif isinstance(certs, list):
        out["certifications"] = [str(c).strip() for c in certs if str(c).strip()]
    elif isinstance(certs, str):
        out["certifications"] = [certs.strip()] if certs.strip() else []
    else:
        out["certifications"] = []

    # header/skills defaults
    if not isinstance(out.get("header"), dict):
        out["header"] = {}
    if not isinstance(out.get("skills"), dict):
        out["skills"] = {}

    if out.get("summary") is None:
        out["summary"] = ""

    return out


def truncate_resume_structured(resume: Dict[str, Any], max_bullets_per_role: int = 8) -> Dict[str, Any]:
    """
    Reduce tokens/timeouts by limiting long bullet lists.
    """
    resume = dict(resume or {})
    exp = resume.get("experience") or []
    if isinstance(exp, list):
        for item in exp:
            if isinstance(item, dict) and isinstance(item.get("bullets"), list):
                item["bullets"] = item["bullets"][:max_bullets_per_role]
    resume["experience"] = exp
    return resume


# ---------------------------
# 1) LLM adapter (OpenAI Responses API)
# ---------------------------
def call_llm_json(prompt: str, system: str = SYSTEM_BASE) -> Dict[str, Any]:
    """
    OpenAI Responses API JSON-only call.

    .env can contain:
      LLM_API_KEY=...
      OPENAI_MODEL=gpt-5
      LLM_ENDPOINT=https://api.openai.com/v1/responses
    """
    endpoint = (os.getenv("LLM_ENDPOINT") or "https://api.openai.com/v1/responses").strip()
    api_key = (os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    model = (os.getenv("OPENAI_MODEL") or "gpt-5").strip()

    if not api_key:
        raise RuntimeError("Missing API key. Set LLM_API_KEY (or OPENAI_API_KEY) in .env.")
    if not endpoint:
        raise RuntimeError("Missing endpoint. Set LLM_ENDPOINT=https://api.openai.com/v1/responses in .env.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "input": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        # Force the model to output a single JSON object (Responses API)
        "text": {"format": {"type": "json_object"}},
    }

    # More resilient network behavior:
    # - connect timeout 30s
    # - read timeout 240s
    timeout = (30, 240)
    attempts = 3
    last_err: Optional[Exception] = None

    for i in range(attempts):
        try:
            r = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)

            # Show real OpenAI error message (instead of just status code)
            if r.status_code >= 400:
                raise RuntimeError(f"OpenAI API error {r.status_code}: {r.text}")

            data = r.json()

            # Extract assistant output text from Responses API structure
            output_items = data.get("output", [])
            texts: List[str] = []
            for item in output_items:
                if item.get("type") == "message":
                    for c in item.get("content", []):
                        if c.get("type") == "output_text" and "text" in c:
                            texts.append(c["text"])

            if not texts:
                raise RuntimeError(f"Unexpected OpenAI response format (no output_text found): {data}")

            # Parse JSON returned by the model
            try:
                return json.loads(texts[0])
            except json.JSONDecodeError as e:
                raise RuntimeError(f"Model did not return valid JSON. Got: {texts[0]}") from e

        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
            last_err = e
            if i == attempts - 1:
                break
            # backoff: 2s, 4s
            time.sleep(2 * (i + 1))

    raise RuntimeError(f"Network error calling OpenAI after {attempts} attempts: {last_err}") from last_err


# ---------------------------
# 2) State schema
# ---------------------------
class JDSignals(BaseModel):
    role_title: Optional[str] = ""
    seniority_level: Optional[str] = ""
    required_skills: List[str] = Field(default_factory=list)
    preferred_skills: List[str] = Field(default_factory=list)
    tools_tech: List[str] = Field(default_factory=list)
    responsibilities: List[str] = Field(default_factory=list)
    keywords_ranked: List[Dict[str, Any]] = Field(default_factory=list)
    red_flags: List[str] = Field(default_factory=list)


class ResumeStructured(BaseModel):
    header: Dict[str, str] = Field(default_factory=dict)
    summary: str = ""
    skills: Dict[str, List[str]] = Field(default_factory=dict)
    experience: List[Dict[str, Any]] = Field(default_factory=list)
    education: List[Dict[str, Any]] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    projects: List[Dict[str, Any]] = Field(default_factory=list)


class GapReport(BaseModel):
    match_score_estimate: int = 0
    missing_required_skills: List[str] = Field(default_factory=list)
    missing_preferred_skills: List[str] = Field(default_factory=list)
    weak_bullets: List[Dict[str, Any]] = Field(default_factory=list)
    suggested_skill_inserts: List[Dict[str, Any]] = Field(default_factory=list)
    keyword_coverage: List[Dict[str, Any]] = Field(default_factory=list)


class UpdatedResume(BaseModel):
    updated_experience: List[Dict[str, Any]] = Field(default_factory=list)
    updated_projects: List[Dict[str, Any]] = Field(default_factory=list)
    updated_summary: str = ""
    updated_skills: Dict[str, List[str]] = Field(default_factory=dict)
    notes: List[str] = Field(default_factory=list)


class Evaluation(BaseModel):
    ats_score: int = 0
    keyword_match_percent: int = 0
    missing_keywords: List[str] = Field(default_factory=list)
    format_risks: List[str] = Field(default_factory=list)
    top_fixes: List[str] = Field(default_factory=list)
    verdict: str = ""


class AgentState(BaseModel):
    jd: str
    resume_raw: str
    allowed_additions: List[str] = Field(default_factory=list)

    jd_signals: Optional[JDSignals] = None
    resume_structured: Optional[ResumeStructured] = None
    gap_report: Optional[GapReport] = None
    updated_resume: Optional[UpdatedResume] = None
    ats_resume_text: Optional[str] = None
    evaluation: Optional[Evaluation] = None


# ---------------------------
# 3) Agents
# ---------------------------
def jd_analyzer(state: AgentState) -> AgentState:
    out = call_llm_json(JD_ANALYZER.format(jd=state.jd))

    # null-safe coercion
    if out.get("role_title") is None:
        out["role_title"] = ""
    if out.get("seniority_level") is None:
        out["seniority_level"] = ""

    state.jd_signals = JDSignals(**out)
    return state


def resume_parser(state: AgentState) -> AgentState:
    out = call_llm_json(RESUME_PARSER.format(resume_raw=state.resume_raw))
    out = normalize_resume_out(out)
    state.resume_structured = ResumeStructured(**out)
    return state


def gap_matcher(state: AgentState) -> AgentState:
    if not state.jd_signals or not state.resume_structured:
        raise RuntimeError("gap_matcher requires jd_signals and resume_structured")

    # Compact JSON + truncate bullets to reduce tokens/timeouts
    jd_json = state.jd_signals.model_dump()
    resume_json = truncate_resume_structured(state.resume_structured.model_dump(), max_bullets_per_role=6)

    out = call_llm_json(
        GAP_MATCHER.format(
            jd_signals=json.dumps(jd_json, ensure_ascii=False),
            resume_structured=json.dumps(resume_json, ensure_ascii=False),
        )
    )
    state.gap_report = GapReport(**out)
    return state


def bullet_rewriter(state: AgentState) -> AgentState:
    if not state.jd_signals or not state.gap_report or not state.resume_structured:
        raise RuntimeError("bullet_rewriter requires jd_signals, gap_report, resume_structured")

    jd_json = state.jd_signals.model_dump()
    gap_json = state.gap_report.model_dump()
    resume_json = truncate_resume_structured(state.resume_structured.model_dump(), max_bullets_per_role=6)

    out = call_llm_json(
        BULLET_REWRITER.format(
            allowed_additions=json.dumps(state.allowed_additions, ensure_ascii=False),
            jd_signals=json.dumps(jd_json, ensure_ascii=False),
            gap_report=json.dumps(gap_json, ensure_ascii=False),
            resume_raw=state.resume_raw,
            resume_structured=json.dumps(resume_json, ensure_ascii=False),
        )
    )
    state.updated_resume = UpdatedResume(**out)
    return state


def ats_formatter(state: AgentState) -> AgentState:
    if not state.updated_resume:
        raise RuntimeError("ats_formatter requires updated_resume")

    out = call_llm_json(
        ATS_FORMATTER.format(updated_resume=state.updated_resume.model_dump_json())
    )
    if "ats_resume_text" not in out:
        raise RuntimeError(f"ATS_FORMATTER must return ats_resume_text. Got: {out}")
    state.ats_resume_text = out["ats_resume_text"]
    return state


def evaluator(state: AgentState) -> AgentState:
    if not state.jd_signals or state.ats_resume_text is None:
        raise RuntimeError("evaluator requires jd_signals and ats_resume_text")

    keywords_ranked = state.jd_signals.keywords_ranked if state.jd_signals else []
    out = call_llm_json(
        EVALUATOR.format(
            jd=state.jd,
            ats_resume_text=state.ats_resume_text,
            keywords_ranked=json.dumps(keywords_ranked, ensure_ascii=False),
        )
    )
    state.evaluation = Evaluation(**out)
    return state


# ---------------------------
# 4) Orchestrator (agentic loop)
# ---------------------------
def run_agentic_resume_builder(
    jd: str,
    resume_raw: str,
    allowed_additions: Optional[List[str]] = None,
    target_score: int = 85,
    max_iters: int = 3,
) -> AgentState:
    state = AgentState(
        jd=jd,
        resume_raw=resume_raw,
        allowed_additions=allowed_additions or [],
    )

    # initial pass
    state = jd_analyzer(state)
    state = resume_parser(state)
    state = gap_matcher(state)

    best_state: Optional[AgentState] = None
    best_score = -1

    for _ in range(1, max_iters + 1):
        state = bullet_rewriter(state)
        state = ats_formatter(state)
        state = evaluator(state)

        score = state.evaluation.ats_score if state.evaluation else 0
        if score > best_score:
            best_score = score
            best_state = state.model_copy(deep=True)

        if score >= target_score:
            break

    return best_state or state


# ---------------------------
# 5) CLI usage
# ---------------------------
if __name__ == "__main__":
    JD_TEXT = """ 
Fluent English;
Bachelor's degree in Engineering, Computer Science, or a related technology program (preferred);
2 to 3 years of experience creating integrations and performing ETL work;
Experience with process analysis, design, field mapping, configuration, and implementation;
Ability to support relevant stakeholders by effectively communicating and answering questions to both technical and non-technical audiences;
Excellent debugging skills;
Experience with SOAP services using XML payload;c
Experience in software engineering with Java, .NET, and SQL;
Experience with major identity providers such as ForgeRock, Ping, and Okta;
Experience with REST API development with a security emphasis, including OAuth2, UMA, OIDC, or SAML.
Other preferred qualifications include:

Experience in global trade or supply chain business, indirect taxes, compliance, and/or tax filing/reporting processes;
Experience in process analysis, design, and process mapping;
Experience creating and executing test cases and test scripts.
#LI-KK1

 """

    RESUME_TEXT = """


MetLife June
2023 - Present
Generative AI Software Engineer Morrisville, NC
*Innovated end-to-end AI and NLP solutions by integrating information retrieval, prompting workflows, and robust
evaluation methodologies to optimize LLM performance and impact across enterprise applications.
*Developed and deployed transformer-based and retrieval-augmented generation (RAG) models in collaboration with
cross-functional Engineering and Product teams, ensuring reliable, production-grade delivery at scale.
*Designed prompting frameworks for in-context learning, controlled generation, and auto-evaluation, improving
consistency and factual accuracy of generative outputs.
*Operationalized MLOps pipelines for monitoring, retraining, and continuous evaluation, maintaining model quality and
uptime in production.
* Drove experimentation on query understanding, hybrid retrieval, and long-document summarization using
transformer architectures and LLM fine-tuning.
* Collaborated with stakeholders to translate legal and domain-specific business needs into actionable AI initiatives
aligned with strategic objectives.
*Published and contributed to peer-reviewed research at top-tier venues (ACL, EMNLP, SIGIR) and co-authored patents
advancing NLP and IR capabilities in the legal AI domain.
TCS- internship Jan 2020 - Aug 2021
Software Engineer
•
I have experience in Agile SCRUM development, specializing in frontend technologies like HTML, CSS, JavaScript,
AngularJS, and Bootstrap to build dynamic UIs. On the backend, I worked with Spring MVC and Java technologies,
developing RESTful and SOAP web services for seamless integrations. I also identified and documented technical
issues while creating reusable AngularJS components for improved application performance and scalability.
University of North Texas Aug 2021 - May 2023
Graduate Research Assistant Dallas, Texas
• Cognitive Analysis Research : Working on deep learning models to analyze cognitive abilities in children aged
between 8-10 using 3D Brain MRI images and the ABCD dataset.
• Evaluating CNN, ResNet, and AlexNet architectures to enhance the performance of cognitive metric analysis.
PROJECTS
Semantic Segmentation | Python, Deep Learning, Image Processing Jan 2015 - May 2019
• Created a model which mainly focuses on precise object delineation within images.
• Achieved accurate object classification and boundary detection, enhancing overall visual comprehension.
Experiences Exchange | Python, React, AWS Dec 2015 - Mar 20219
• Built a UI that facilitates the sharing and updating student experiences through the creation and review of posts.
• Additionally, the platform offers valuable recommendations and guidance for career.
TECHNICAL SKILLS
Languages: Python, C++, C, ReactJS, JavaScript, Typescript, SQL, PHP, NoSql, Java, HTML, CSS
Frameworks: Rust, Django, Flask, Node.js, Hadoop, FastAPI, AngularJS
Libraries: Pandas, NumPy, Matplotlib, NLTK, Bootstrap, Jest, jQuery
Certifications: AWS Cloud Practitioner
"""

    ALLOWED_ADDITIONS = ["Kafka", "Spark", "Databricks", "LangGraph"]

    final_state = run_agentic_resume_builder(
        jd=JD_TEXT,
        resume_raw=RESUME_TEXT,
        allowed_additions=ALLOWED_ADDITIONS,
        target_score=85,
        max_iters=3,
    )

    print("\n================ ATS RESUME (FINAL) ================\n")
    print(final_state.ats_resume_text or "")

    print("\n================ SCORE REPORT ================\n")
    if final_state.evaluation:
        print(final_state.evaluation.model_dump_json(indent=2))
    else:
        print("{}")

    with open("ATS_Resume.txt", "w", encoding="utf-8") as f:
        f.write(final_state.ats_resume_text or "")

    with open("ATS_Report.json", "w", encoding="utf-8") as f:
        f.write(final_state.evaluation.model_dump_json(indent=2) if final_state.evaluation else "{}")

    print("\nSaved: ATS_Resume.txt, ATS_Report.json")
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              