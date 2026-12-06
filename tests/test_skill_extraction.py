"""Tests for app.services.skill_extraction + resume skill persistence/display."""
import io

from app.services.resume_service import extract_basic_facts, is_insufficient_text
from app.services.skill_extraction import extract_skills
from tests.conftest import register


# --- 1. simple comma-separated technical skills section ---------------------
def test_simple_comma_separated_section():
    text = "Technical Skills\nPython, Java, C++, JavaScript, SQL, Git"
    skills = extract_skills(text)
    for s in ["Python", "Java", "C++", "JavaScript", "SQL", "Git"]:
        assert s in skills, skills


# --- 2. skills divided into categories --------------------------------------
def test_categorized_skills():
    text = (
        "TECHNICAL SKILLS\n"
        "Programming Languages: Python, Java, C++, JavaScript\n"
        "Frameworks: Flask, Django, React.js, TensorFlow\n"
        "Libraries: NumPy, Pandas, Matplotlib, Scikit-learn\n"
        "Databases: MySQL, PostgreSQL, MongoDB\n"
        "Tools: Git, GitHub, VS Code, Jupyter Notebook\n"
        "AI/ML: Machine Learning, Deep Learning, NLP, Generative AI\n"
        "Other: HTML, CSS, Bootstrap, REST API"
    )
    skills = extract_skills(text)
    expected = [
        "Python", "Java", "C++", "JavaScript", "Flask", "Django", "React.js", "TensorFlow",
        "NumPy", "Pandas", "Matplotlib", "Scikit-learn", "MySQL", "PostgreSQL", "MongoDB",
        "Git", "GitHub", "VS Code", "Jupyter Notebook", "Machine Learning", "Deep Learning",
        "NLP", "Generative AI", "HTML", "CSS", "Bootstrap",
    ]
    for s in expected:
        assert s in skills, f"missing {s}: {skills}"
    # category labels are not skills
    for label in ["Programming Languages", "Frameworks", "Databases", "Tools", "Other", "AI/ML"]:
        assert label not in skills, skills


# --- 3. multi-word technologies ---------------------------------------------
def test_multi_word_technologies():
    text = "Skills: Machine Learning, Deep Learning, Natural Language Processing, Power BI, React Native, Scikit-learn, Spring Boot, Visual Studio Code"
    skills = extract_skills(text)
    for s in ["Machine Learning", "Deep Learning", "Natural Language Processing", "Power BI",
              "React Native", "Scikit-learn", "Spring Boot"]:
        assert s in skills, skills
    # Machine Learning and Deep Learning remain separate
    assert "Machine Learning" in skills and "Deep Learning" in skills


# --- 4. skills only in project descriptions ---------------------------------
def test_skills_in_projects():
    text = (
        "PROJECTS\n"
        "Sentiment Analyzer: Built an NLP model with Python, TensorFlow, Keras and scikit-learn; "
        "stored results in MongoDB and served via a Flask REST API."
    )
    skills = extract_skills(text)
    for s in ["Python", "TensorFlow", "Keras", "Scikit-learn", "MongoDB", "Flask"]:
        assert s in skills, skills


# --- 5. skills in internship / experience -----------------------------------
def test_skills_in_experience():
    text = (
        "EXPERIENCE\n"
        "Software Engineering Intern, Acme (2023)\n"
        "Developed a web application using Python, Flask, MySQL, SQLAlchemy, and Bootstrap. "
        "Wrote unit tests; used Git and Docker for CI/CD."
    )
    skills = extract_skills(text)
    for s in ["Python", "Flask", "MySQL", "SQLAlchemy", "Bootstrap", "Git", "Docker", "CI/CD"]:
        assert s in skills, skills


# --- 6. different capitalization and aliases ---------------------------------
def test_case_and_aliases():
    text = "python, PYTHON, Python; scikit-learn / Scikit-Learn / sklearn; Power BI, powerbi; reactjs; nodejs; VueJS"
    skills = extract_skills(text)
    lowered = [s.lower() for s in skills]
    assert lowered.count("python") == 1, skills
    assert sum(1 for s in skills if s.lower().replace("-", "").replace(" ", "") == "scikitlearn") == 1, skills
    assert "Scikit-learn" in skills, skills
    assert sum(1 for s in skills if s.lower().replace(" ", "") == "powerbi") == 1, skills
    assert "Power BI" in skills
    # ReactJS maps to React.js; nodejs -> Node.js; VueJS -> Vue.js
    assert "React.js" in skills, skills
    assert "Node.js" in skills, skills
    assert "Vue.js" in skills, skills
    # alias matching is case-insensitive for known skills
    assert "Python" in skills


# --- 7. repeated skills across sections -> deduped --------------------------
def test_repeated_skills_deduped():
    text = (
        "Technical Skills\nPython, Flask, MySQL\n\n"
        "PROJECTS\nBuilt a blog with Python and Flask backed by MySQL.\n\n"
        "EXPERIENCE\nUsed Python, Flask and MySQL in production."
    )
    skills = extract_skills(text)
    assert len([s for s in skills if s.lower() == "python"]) == 1, skills
    assert len([s for s in skills if s.lower() == "flask"]) == 1, skills
    assert len([s for s in skills if s.lower() == "mysql"]) == 1, skills


# --- 8. confusing terms not merged ------------------------------------------
def test_confusing_terms_not_merged():
    text = "C, C++, C#, JavaScript, Node.js, Node, React, React.js, NLP, NLTK, Machine Learning, Deep Learning"
    skills = extract_skills(text)
    for s in ["C", "C++", "C#", "JavaScript", "Node.js", "Node", "React", "React.js", "NLP", "NLTK",
              "Machine Learning", "Deep Learning"]:
        assert s in skills, f"missing {s}: {skills}"
    # distinct, not merged
    assert len(skills) == len(set(s.lower() for s in skills))
    assert "java" not in [s.lower() for s in skills]  # JavaScript != Java
    # C not confused with C++ / C#
    assert "c" in [s.lower() for s in skills]


# --- 9. bullets + unusual separators ----------------------------------------
def test_bullets_and_unusual_separators():
    text = (
        "Skills:\n"
        "- Python\n- Flask\n- MySQL\n"
        "* React.js | Node.js | TensorFlow\n"
        "• Git, GitHub; Docker\n"
        "Keras / Kubernetes / REST APIs"
    )
    skills = extract_skills(text)
    for s in ["Python", "Flask", "MySQL", "React.js", "Node.js", "TensorFlow", "Git", "GitHub",
              "Docker", "Keras", "Kubernetes"]:
        assert s in skills, f"missing {s}: {skills}"


# --- 10. very little / no extracted text (scanned PDF) ----------------------
def test_insufficient_text_detection():
    assert is_insufficient_text("")
    assert is_insufficient_text("   ")
    assert is_insufficient_text("x")
    assert is_insufficient_text("page 1 of 2")
    assert not is_insufficient_text("Technical Skills Python Flask MySQL Git Docker")
    # extraction on empty text yields no skills, not a crash
    assert extract_skills("") == []
    assert extract_basic_facts("")["skills"] == ""


# --- precision: soft skills / ordinary words are NOT technical skills -------
def test_soft_skills_not_technical():
    text = "Skills: Python, Flask\nSoft Skills: communication, teamwork, leadership, problem solving, time management, creativity"
    skills = [s.lower() for s in extract_skills(text)]
    assert "python" in skills and "flask" in skills
    for soft in ["communication", "teamwork", "leadership", "problem solving", "time management", "creativity"]:
        assert soft not in skills, skills
    for ordinary in ["development", "management", "communication"]:
        assert ordinary not in skills


def test_ordinary_words_not_technical():
    text = "I am a hardworking developer with great communication, teamwork and problem solving. " \
           "Strong development and management experience."
    skills = [s.lower() for s in extract_skills(text)]
    for w in ["development", "communication", "management", "problem solving", "teamwork", "hardworking"]:
        assert w not in skills, skills


def test_no_hallucination():
    """Every extracted skill must literally occur in the source (case-insensitive)."""
    from app.services.skill_extraction import _ALIAS_MATCHES
    text = "Senior Engineer. Proficient in Python and Flask. Built REST APIs."
    for skill in extract_skills(text):
        matched = skill.lower() in text.lower()
        if not matched:
            matched = any(canonical == skill and pat.search(text) for pat, canonical, _len in _ALIAS_MATCHES)
        assert matched, skill


# --- integration: full upload -> database -> review display ------------------
def _pdf_bytes(text="placeholder"):
    content = (
        b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
        b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
        b"4 0 obj<</Length 200>>stream\nBT /F1 12 Tf 72 720 Td ("
        + text.encode()[:180] +
        b") Tj ET\nendstream\nendobj\ntrailer<</Root 1 0 R>>\n%%EOF"
    )
    return content


def test_upload_to_database_workflow(client, app):
    register(client)
    rv = client.post(
        "/resume/",
        data={"resume": (io.BytesIO(_pdf_bytes("Technical Skills Python Flask MySQL Git Docker")), "cv.pdf")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert rv.status_code == 200
    # a scanned/empty PDF should not crash and should surface a clear message
    rv = client.post(
        "/resume/",
        data={"resume": (io.BytesIO(_pdf_bytes("x")), "scan.pdf")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert rv.status_code == 200


def _make_real_pdf(text: str) -> bytes:
    """Minimal valid one-page PDF with real extractable text."""
    safe = text.replace("\\", "").replace("(", "").replace(")", "")
    stream = ("BT /F1 12 Tf 72 720 Td (" + safe + ") Tj ET").encode("latin-1")
    objs = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length " + str(len(stream)).encode() + b">>\nstream\n" + stream + b"\nendstream",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += str(i).encode() + b" 0 obj\n" + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 " + str(len(objs) + 1).encode() + b"\n0000000000 65535 f \n"
    for off in offsets:
        out += ("%010d 00000 n \n" % off).encode()
    out += b"trailer<</Size " + str(len(objs) + 1).encode() + b"/Root 1 0 R>>\nstartxref\n" + str(xref).encode() + b"\n%%EOF"
    return bytes(out)


def test_full_pdf_upload_to_database(client, app):
    """PDF -> text extraction -> skill extraction -> ResumeFact persistence -> review page."""
    register(client)
    body = (
        "Jane Doe Technical Skills Programming Languages Python Java C++ JavaScript "
        "Frameworks Flask Django React.js TensorFlow Libraries NumPy Pandas Scikit-learn "
        "Databases MySQL PostgreSQL MongoDB Tools Git GitHub VS Code Jupyter Notebook "
        "AI ML Machine Learning Deep Learning NLP Generative AI Other HTML CSS Bootstrap REST API"
    )
    rv = client.post(
        "/resume/",
        data={"resume": (io.BytesIO(_make_real_pdf(body)), "resume.pdf")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert rv.status_code == 200

    from app.extensions import db  # noqa
    from app.models.resume import Resume, ResumeFact

    with app.app_context():
        resume = Resume.query.order_by(Resume.id.desc()).first()
        assert resume is not None
        skills_fact = ResumeFact.query.filter_by(resume_id=resume.id, field_key="skills").first()
        assert skills_fact is not None, "skills fact not saved"
        stored = [s.strip() for s in (skills_fact.field_value or "").split(",") if s.strip()]
        # correct resume + user relationship
        assert resume.user_id is not None
        # every extracted skill persisted; nothing truncated
        for s in ["Python", "Java", "C++", "JavaScript", "Flask", "Django", "React.js", "TensorFlow",
                  "NumPy", "Pandas", "Scikit-learn", "MySQL", "PostgreSQL", "MongoDB", "Git", "GitHub",
                  "VS Code", "Jupyter Notebook", "Machine Learning", "Deep Learning", "NLP",
                  "Generative AI", "HTML", "CSS", "Bootstrap"]:
            assert s in stored, f"missing {s}: {stored}"
        # no duplicates
        assert len(stored) == len(set(s.lower() for s in stored)), stored
        rid = resume.id

    # review page renders all extracted skills as chips
    rv = client.get(f"/resume/{rid}/review")
    assert rv.status_code == 200
    page = rv.get_data(as_text=True)
    for s in ["Python", "Flask", "Scikit-learn", "Machine Learning", "MongoDB", "Generative AI"]:
        assert s in page, s


def test_extract_basic_facts_uses_full_extractor():
    text = (
        "Technical Skills\nProgramming Languages: Python, Java, C++, JavaScript\n"
        "Frameworks: Flask, Django, React.js, TensorFlow\nDatabases: MySQL, PostgreSQL, MongoDB\n"
        "Tools: Git, GitHub, VS Code, Jupyter Notebook\nAI/ML: Machine Learning, Deep Learning, NLP, Generative AI\n"
        "Other: HTML, CSS, Bootstrap, REST API"
    )
    facts = extract_basic_facts(text)
    skills = facts["skills"]
    stored = [s.strip() for s in skills.split(",") if s.strip()]
    for s in ["Python", "Java", "C++", "JavaScript", "Flask", "Django", "React.js", "TensorFlow",
              "MySQL", "PostgreSQL", "MongoDB", "Git", "GitHub", "VS Code", "Jupyter Notebook",
              "Machine Learning", "Deep Learning", "NLP", "Generative AI", "HTML", "CSS", "Bootstrap"]:
        assert s in stored, f"missing {s}: {stored}"
