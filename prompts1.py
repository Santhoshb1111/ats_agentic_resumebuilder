# prompts.py

SYSTEM_BASE = """You are an expert ATS resume optimization agent.
Output MUST be valid JSON only. No markdown, no commentary."""

JD_ANALYZER = """Analyze the JOB DESCRIPTION text and extract ATS-relevant signals.

Return JSON with:
- role_title
- seniority_level (Intern/Junior/Mid/Senior/Staff/Principal/Manager)
- required_skills (list)
- preferred_skills (list)
- tools_tech (list)
- responsibilities (list)
- keywords_ranked (list of objects like: {{"keyword":"Python","importance":5}})
- red_flags (list) e.g. "requires security clearance"

JOB DESCRIPTION:
{jd}
"""

RESUME_PARSER = """Parse the RAW RESUME text into a structured schema.

Return JSON with:
- header: {{"name":"","email":"","phone":"","location":"","linkedin":"","github":""}}
- summary (string)
- skills: {{"languages":[],"frameworks":[],"cloud":[],"databases":[],"tools":[],"concepts":[]}}
- experience: list of {{"company":"","role":"","start":"","end":"","location":"","bullets":[]}}
- education: list of {{"school":"","degree":"","start":"","end":""}}
- certifications: list of strings
- projects: list of {{"name":"","bullets":[],"tech":[]}}

RAW RESUME:
{resume_raw}
"""

GAP_MATCHER = """Compare JD signals with the parsed resume.

Return JSON with:
- match_score_estimate (integer 0-100)
- missing_required_skills (list of strings)
- missing_preferred_skills (list of strings)
- weak_bullets (list of objects like: {{"company":"","role":"","bullet":"","why_weak":""}})
- suggested_skill_inserts (list of objects like: {{"skill":"","where_to_place":"skills|summary|experience","note":""}})
- keyword_coverage (list of objects like: {{"keyword":"","present":true,"where":""}})


JD SIGNALS:
{jd_signals}

RESUME STRUCTURED:
{resume_structured}
"""

BULLET_REWRITER = """Rewrite resume bullets to maximize ATS alignment and impact.
Rules:
- Keep truthfulness: never invent employers, titles, dates, tools not mentioned in resume_raw or explicitly allowed in "allowed_additions".
- Each bullet should follow: Action + Skill/Tool + Outcome + Metric (metric optional if unavailable).
- Prefer strong verbs, remove vague phrases like "worked on".
- Include missing REQUIRED keywords where genuinely applicable; if not applicable, propose as "project bullet" instead.
- Keep bullets <= 2 lines.

Return JSON with:
- updated_experience (same structure as resume_structured.experience)
- updated_projects (same structure as resume_structured.projects)
- updated_summary (string)
- updated_skills (skills object)
- notes (list) explaining changes briefly

allowed_additions (skills you are allowed to add ONLY if consistent with resume_raw): {allowed_additions}

JD SIGNALS:
{jd_signals}

GAP REPORT:
{gap_report}

RESUME_RAW (source of truth):
{resume_raw}

RESUME_STRUCTURED:
{resume_structured}
"""

ATS_FORMATTER = """Generate an ATS-safe resume in plain text (one-column).
Rules:
- Standard headings: SUMMARY, SKILLS, EXPERIENCE, PROJECTS, EDUCATION, CERTIFICATIONS
- No tables, no icons, no columns, no unusual characters
- Keep it concise: ideally 1 page unless senior with lots of impact
Return JSON with:
- ats_resume_text (string)

UPDATED RESUME:
{updated_resume}
"""

EVALUATOR = """Evaluate ATS readiness and JD alignment.
Return JSON with:
- ats_score (0-100)
- keyword_match_percent (0-100)
- missing_keywords (list)
- format_risks (list)
- top_fixes (list)
- verdict (string)

JOB DESCRIPTION:
{jd}

ATS RESUME TEXT:
{ats_resume_text}

KEYWORDS RANKED:
{keywords_ranked}
"""
