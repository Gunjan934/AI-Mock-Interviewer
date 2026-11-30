"""Seed the question bank.

The seed list is idempotent: ``seed_questions()`` skips questions whose text
already exists. It is called by the tests and can be called manually from a
Python shell; no CLI command is registered.
"""
from app.extensions import db
from app.models.question import Question

SEED = [
    # Python Developer
    ("Explain list vs tuple in Python and when you would use each.", "Python Developer", "technical", "beginner", "python basics", ["list", "tuple", "mutable", "immutable"]),
    ("How does Python manage memory and what is the GIL?", "Python Developer", "technical", "standard", "internals", ["memory", "gil", "reference", "garbage"]),
    ("Design a rate limiter in Python for a Flask API.", "Python Developer", "technical", "challenging", "system design", ["rate", "token", "redis", "limit"]),
    ("Tell me about a Python bug that was hard to find and how you fixed it.", "Python Developer", "behavioral", "standard", "debugging", ["debug", "bug", "fix", "test"]),
    ("How do you handle disagreements during code review?", "Python Developer", "hr", "beginner", "teamwork", ["review", "feedback", "team", "communicat"]),
    # Backend Developer
    ("Explain REST principles and idempotency.", "Backend Developer", "technical", "standard", "api design", ["rest", "idempoten", "http", "resource"]),
    ("How would you design database indexes for a slow query?", "Backend Developer", "technical", "standard", "databases", ["index", "query", "explain", "database"]),
    ("Describe vertical vs horizontal scaling for an API service.", "Backend Developer", "technical", "challenging", "scaling", ["scaling", "horizontal", "vertical", "load"]),
    ("Describe a time you resolved a production outage.", "Backend Developer", "behavioral", "standard", "ownership", ["outage", "incident", "fix", "monitor"]),
    ("Why do you want to work as a backend developer here?", "Backend Developer", "hr", "beginner", "motivation", ["backend", "motivat", "team", "role"]),
    # Data Analyst
    ("Explain GROUP BY vs window functions in SQL.", "Data Analyst", "technical", "standard", "sql", ["sql", "group by", "window", "aggregat"]),
    ("How do you handle missing data before analysis?", "Data Analyst", "technical", "beginner", "data cleaning", ["missing", "null", "imput", "clean"]),
    ("Design an A/B test for a checkout page change.", "Data Analyst", "technical", "challenging", "experimentation", ["hypothesis", "sample", "metric", "significan"]),
    ("Tell me about a dashboard that changed a business decision.", "Data Analyst", "behavioral", "standard", "impact", ["dashboard", "decision", "metric", "stakeholder"]),
    ("How do you explain technical results to non-technical stakeholders?", "Data Analyst", "hr", "beginner", "communication", ["communicat", "stakeholder", "explain", "visual"]),
    # Software Developer
    ("Explain OOP pillars with an example.", "Software Developer", "technical", "beginner", "oop", ["encapsulation", "inheritance", "polymorphism", "abstraction"]),
    ("What happens when you type a URL in a browser?", "Software Developer", "technical", "standard", "fundamentals", ["dns", "http", "tcp", "render"]),
    ("Design a URL shortener.", "Software Developer", "technical", "challenging", "system design", ["hash", "database", "scale", "redirect"]),
    ("Describe a conflict in a team project and how you resolved it.", "Software Developer", "behavioral", "standard", "teamwork", ["conflict", "team", "resolv", "communicat"]),
    ("Where do you see yourself growing as a developer?", "Software Developer", "hr", "beginner", "growth", ["growth", "learn", "goal", "skill"]),
    # ML Engineer
    ("Explain bias-variance tradeoff.", "Machine Learning Engineer", "technical", "standard", "ml theory", ["bias", "variance", "overfit", "underfit"]),
    ("How do you evaluate a classification model on imbalanced data?", "Machine Learning Engineer", "technical", "standard", "evaluation", ["precision", "recall", "f1", "roc", "pr"]),
    ("Design a training pipeline for a text classifier.", "Machine Learning Engineer", "technical", "challenging", "pipelines", ["pipeline", "features", "training", "validation", "deploy"]),
    ("Tell me about an ML experiment that failed and what you learned.", "Machine Learning Engineer", "behavioral", "standard", "experimentation", ["experiment", "fail", "learn", "metric"]),
    ("How do you keep up with new ML research?", "Machine Learning Engineer", "hr", "beginner", "learning", ["learn", "paper", "research", "practice"]),
]


def seed_questions() -> int:
    count = 0
    for text, role, category, difficulty, competency, keywords in SEED:
        exists = Question.query.filter_by(text=text).first()
        if exists:
            continue
        db.session.add(Question(
            text=text, role=role, category=category, difficulty=difficulty,
            competency=competency, keywords=keywords, is_active=True,
        ))
        count += 1
    db.session.commit()
    return count
