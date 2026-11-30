from flask import Blueprint, render_template, request
from flask_login import login_required

from app.models.question import VALID_CATEGORIES, VALID_ROLES, Question

bp = Blueprint("questions", __name__, url_prefix="/questions")


@bp.route("/", methods=["GET"])
@login_required
def index():
    role = request.args.get("role", "")
    category = request.args.get("category", "")
    q = Question.query.filter_by(is_active=True)
    if role:
        q = q.filter(Question.role == role)
    if category:
        q = q.filter(Question.category == category)
    return render_template(
        "interview/bank.html", questions=q.order_by(Question.id).all(),
        roles=VALID_ROLES, categories=VALID_CATEGORIES,
        selected_role=role, selected_category=category,
    )
