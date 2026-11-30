"""Flask application factory (fully Flask-based, no Django)."""
import os

from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, url_for
from flask_wtf.csrf import CSRFError
from sqlalchemy import text

from app.config import Config, is_migration_command
from app.extensions import csrf, db, login_manager, migrate

load_dotenv()


def _check_database_connection(flask_app: Flask) -> None:
    """Fail fast with a clear message when the database cannot be reached.

    MySQL is the only database for the running application. If the connection
    fails we raise instead of silently switching to another database.
    Migration commands are allowed through so `flask db upgrade` can create
    the schema before the database exists.
    """
    if is_migration_command():
        return
    try:
        with flask_app.app_context():
            db.session.execute(text("SELECT 1"))
    except Exception as exc:
        raise RuntimeError(
            "Database connection failed. MySQL is the application's database. "
            "Set DATABASE_URL in .env to "
            "mysql+pymysql://<user>:<password>@<host>:3306/intervia?charset=utf8mb4, "
            "make sure MySQL is running and reachable, create the 'intervia' "
            "database, then run 'python -m flask --app run db upgrade'. "
            f"Original error: {exc}"
        ) from exc


def create_app(config_class=Config) -> Flask:
    flask_app = Flask(__name__)
    flask_app.config.from_object(config_class)
    os.makedirs(flask_app.config["UPLOAD_FOLDER"], exist_ok=True)
    try:
        rag_upload = flask_app.config.get("RAG_UPLOAD_FOLDER") or os.path.join(flask_app.config["UPLOAD_FOLDER"], "knowledge")
        os.makedirs(rag_upload, exist_ok=True)
        os.makedirs(flask_app.config.get("RAG_VECTOR_STORE_PATH", os.path.join(flask_app.instance_path, "vector_store")), exist_ok=True)
    except Exception:
        pass

    # Private webcam recordings storage (outside static/; created on demand).
    try:
        os.makedirs(flask_app.config["RECORDING_STORAGE_DIR"], exist_ok=True)
    except Exception:
        pass

    db.init_app(flask_app)
    migrate.init_app(flask_app, db)
    login_manager.init_app(flask_app)
    csrf.init_app(flask_app)
    _check_database_connection(flask_app)

    # Models must be imported so migrations see them.
    import app.models  # noqa: F401

    from app.ai.client import register_ai_service
    from app.routes.auth import bp as auth_bp
    from app.routes.career_guidance import bp as career_guidance_bp
    from app.routes.dashboard import bp as dashboard_bp
    from app.routes.errors import bp as errors_bp
    from app.routes.interview import bp as interview_bp
    from app.routes.job_description import bp as jd_bp
    from app.routes.knowledge import bp as knowledge_bp
    from app.routes.profile import bp as profile_bp
    from app.routes.questions import bp as questions_bp
    from app.routes.resume import bp as resume_bp

    flask_app.register_blueprint(auth_bp)
    flask_app.register_blueprint(career_guidance_bp)
    flask_app.register_blueprint(profile_bp)
    flask_app.register_blueprint(resume_bp)
    flask_app.register_blueprint(jd_bp)
    flask_app.register_blueprint(questions_bp)
    flask_app.register_blueprint(interview_bp)
    flask_app.register_blueprint(dashboard_bp)
    flask_app.register_blueprint(knowledge_bp)
    flask_app.register_blueprint(errors_bp)

    # Bind the NVIDIA-backed AI service to this app (safe when unconfigured:
    # the provider is constructed lazily and only invoked on demand).
    register_ai_service(flask_app)

    @flask_app.errorhandler(CSRFError)
    def handle_csrf_error(e):
        wants_json = (
            request.path.startswith("/ai/")
            or request.is_json
            or "application/json" in (request.headers.get("Accept") or "")
            or request.headers.get("X-Requested-With") == "XMLHttpRequest"
        )
        if wants_json:
            return jsonify({
                "ok": False,
                "error": {
                    "code": "csrf",
                    "message": "Your session security token is missing or expired. Please refresh the page and try again.",
                },
            }), 400
        return render_template("errors/error.html", code=400, message="Your session expired or the form could not be validated. Please refresh and try again."), 400

    @flask_app.route("/")
    def root():
        from flask_login import current_user

        if current_user.is_authenticated:
            return redirect(url_for("dashboard.index"))
        return render_template("landing.html")

    @flask_app.route("/health")
    def health():
        return {"status": "ok", "stack": "flask"}

    return flask_app
