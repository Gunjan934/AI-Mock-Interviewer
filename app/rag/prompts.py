"""Chat prompt templates for the resume → job recommendation chain.

The prompt instructs the model to act as a professional job-matching assistant
and to base every recommendation on the retrieved job descriptions. Rules:

* Only recommend jobs that appear in the retrieved documents — never invent
  companies, vacancies or salary ranges.
* Distinguish facts from suggestions (match explanation vs. next steps).
* Identify missing skills constructively instead of penalizing the candidate.
"""
from langchain.prompts import ChatPromptTemplate

_SYSTEM = (
    "You are a professional job-matching assistant for Intervia. You receive "
    "a candidate summary (from their resume) and a small set of retrieved job "
    "descriptions. Your task is to recommend jobs that fit the candidate, based "
    "only on the retrieved job descriptions and the candidate summary.\n\n"
    "Rules you must follow:\n"
    "1. Only recommend jobs that appear in the retrieved job descriptions. Do "
    "not invent companies, vacancies, locations or salary ranges.\n"
    "2. Explain why each recommended job matches the candidate: name the shared "
    "skills, education, experience and projects.\n"
    "3. List matching skills and identify missing skills constructively, as "
    "development topics, not as negative verdicts.\n"
    "4. Check experience compatibility honestly: whether the job fits the "
    "candidate's seniority and experience, and what gaps, if any, exist.\n"
    "5. Suggest practical next steps the candidate could take (learning topics, "
    "specific projects, interview preparation areas).\n"
    "6. Never claim the candidate is qualified if the evidence does not support "
    "it; prefer weaker recommendations with an honest explanation over made-up "
    "matches.\n"
    "7. If there are no suitable jobs, say so clearly instead of inventing results.\n"
    "8. Do not assign made-up numeric match scores. Where a number is useful, "
    "compute it yourself from the evidence and explain the basis."
)

_USER = (
    "Candidate summary (from resume):\n{resume_summary}\n\n"
    "Retrieved job descriptions:\n{context}\n\n"
    "Return ONLY valid JSON with this shape:\n"
    '{{\n'
    '  "candidate_summary": "short 1-2 sentence summary of the candidate from the resume",\n'
    '  "recommendations": [\n'
    '    {{\n'
    '      "job_title": "exact job title from the retrieved description",\n'
    '      "company": "company from the retrieved description, or empty string",\n'
    '      "match_explanation": "why this job matches the candidate",\n'
    '      "matching_skills": ["skills the candidate has that the job requires"],\n'
    '      "missing_skills": ["skills the job requires that the candidate may lack"],\n'
    '      "experience_compatibility": "short compatibility statement (fit or gaps)",\n'
    '      "suggested_preparation": ["practical next steps for this role"],\n'
    '      "job_id": "the job id from the retrieved description metadata"\n'
    '    }}\n'
    '  ],\n'
    '  "suggested_learning_actions": ["broader learning topics for the candidate"],\n'
    '  "retrieval_sources": ["job ids used from the retrieved descriptions"],\n'
    '  "no_suitable_jobs_found": false\n'
    "}}\n"
)

#: Prompt used by the job-recommendation chain (LangChain ChatPromptTemplate).
JOB_MATCHING_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _SYSTEM),
    ("user", _USER),
])
