"""Flask application factory (fully Flask-based, no Django)."""
import logging
import os

from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, url_for
from flask_wtf.csrf import CSRFError
from sqlalchemy import text
from werkzeug.middleware.proxy_fix import ProxyFix

from app.config import (
    DEFAULT_DATABASE_URL,
    Config,
    is_migration_command,
    require_mysql_ssl_ca,
    resolve_mysql_ssl_ca,
)
from app.extensions import csrf, db, login_manager, migrate, oauth

load_dotenv()

_DEV_SECRET_KEY = "dev-secret-key-change-me"


def _configure_logging(flask_app: Flask) -> None:
    """Log to stdout/stderr so Render captures application logs."""
    level = (flask_app.config.get("LOG_LEVEL") or "INFO").upper()
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    flask_app.logger.setLevel(level)


def _check_production_config(flask_app: Flask) -> None:
    """Fail fast on unsafe production settings (never on local development)."""
    if not flask_app.config.get("IS_PRODUCTION"):
        return
    secret = (flask_app.config.get("SECRET_KEY") or "").strip()
    if not secret or secret == _DEV_SECRET_KEY:
        raise RuntimeError(
            "SECRET_KEY must be set to a strong random value when APP_ENV=production."
        )
    if flask_app.config.get("SQLALCHEMY_DATABASE_URI") == DEFAULT_DATABASE_URL:
        raise RuntimeError("DATABASE_URL must be set when APP_ENV=production.")


def _apply_mysql_ssl_config(flask_app: Flask) -> None:
    """Merge the MySQL CA (SSL) config before ``db.init_app()`` creates the engine.

    Reads ``MYSQL_SSL_CA`` (legacy alias ``DATABASE_SSL_CA``) from the
    environment — on Render this is ``/etc/secrets/ca.pem``, the Aiven CA
    certificate uploaded as a Secret File — and merges
    ``connect_args={"ssl": {"ca": <path>}}`` into the existing
    ``SQLALCHEMY_ENGINE_OPTIONS``. Existing pool/connect settings are
    preserved and the (shared) Config-class dicts are never mutated. With
    PyMySQL 1.1.1 that dict builds an SSL context using that CA with
    ``CERT_REQUIRED`` verification and hostname checking, so the server
    certificate is verified. ``ssl-mode`` is *not* a PyMySQL argument and
    is never used.

    No-ops when the variable is unset (local development keeps its
    existing behaviour) and for non-MySQL URIs (isolated test fixtures),
    where any inherited PyMySQL-only ``ssl`` connect arg is stripped so
    SQLite never receives it. Raises ``RuntimeError`` when a CA path is
    configured for MySQL but the file is missing, instead of silently
    connecting without SSL. Credentials are never logged here.
    """
    uri = str(flask_app.config.get("SQLALCHEMY_DATABASE_URI") or "")
    options = dict(flask_app.config.get("SQLALCHEMY_ENGINE_OPTIONS") or {})
    connect_args = dict(options.get("connect_args") or {})

    if not uri.startswith("mysql"):
        if "ssl" in connect_args:
            connect_args.pop("ssl", None)
            options["connect_args"] = connect_args
            flask_app.config["SQLALCHEMY_ENGINE_OPTIONS"] = options
        return

    ca_path = resolve_mysql_ssl_ca()
    if not ca_path:
        return
    require_mysql_ssl_ca(ca_path)
    ssl_config = (
        dict(connect_args.get("ssl"))
        if isinstance(connect_args.get("ssl"), dict)
        else {}
    )
    ssl_config["ca"] = ca_path
    connect_args["ssl"] = ssl_config
    options["connect_args"] = connect_args
    flask_app.config["SQLALCHEMY_ENGINE_OPTIONS"] = options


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


def _register_google_oauth(flask_app) -> None:
    """Register Google OIDC (Authlib). Credentials ONLY from env; never hardcoded.

    Safe when unconfigured: `google_configured` is False and the Google route
    shows a clear message instead of breaking. State + nonce validated by
    Authlib; ID token verified (issuer/audience/signature) before use.
    """
    client_id = (flask_app.config.get("GOOGLE_CLIENT_ID") or "").strip()
    client_secret = (flask_app.config.get("GOOGLE_CLIENT_SECRET") or "").strip()
    flask_app.config["GOOGLE_OAUTH_CONFIGURED"] = bool(client_id and client_secret)
    # SAFE diagnostics: presence only, NEVER the secret value.
    _glog = logging.getLogger(__name__)
    _glog.info(
        "Google OAuth configured=%s GOOGLE_CLIENT_ID_present=%s GOOGLE_CLIENT_SECRET_present=%s "
        "app_config_id=%s app_config_secret=%s env_id=%s env_secret=%s",
        bool(client_id and client_secret), bool(client_id), bool(client_secret),
        bool(flask_app.config.get("GOOGLE_CLIENT_ID")), bool(flask_app.config.get("GOOGLE_CLIENT_SECRET")),
        bool(os.environ.get("GOOGLE_CLIENT_ID")), bool(os.environ.get("GOOGLE_CLIENT_SECRET")),
    )
    try:
        oauth.register(
            name="google",
            client_id=client_id or None,
            client_secret=client_secret or None,
            server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
            client_kwargs={"scope": "openid email profile", "prompt": "select_account"},
        )
    except Exception:
        # registration structure present; not configured/fetchable now
        pass


def create_app(config_class=Config) -> Flask:
    flask_app = Flask(__name__)
    flask_app.config.from_object(config_class)
    # Render (like most PaaS) terminates TLS and proxies requests. Trust one
    # proxy hop so url_for(_external=True), OAuth redirect URIs and secure
    # cookies see the real https scheme/host. No effect locally.
    flask_app.wsgi_app = ProxyFix(flask_app.wsgi_app, x_for=1, x_proto=1, x_host=1)
    _configure_logging(flask_app)
    _env_base = os.path.abspath(os.path.dirname(__file__) + "/..")
    load_dotenv(os.path.join(_env_base, ".env"), override=False)
    _check_production_config(flask_app)
    _gid = (os.environ.get("GOOGLE_CLIENT_ID") or flask_app.config.get("GOOGLE_CLIENT_ID") or "").strip()
    _gsec = (os.environ.get("GOOGLE_CLIENT_SECRET") or flask_app.config.get("GOOGLE_CLIENT_SECRET") or "").strip()
    flask_app.config["GOOGLE_CLIENT_ID"] = _gid
    flask_app.config["GOOGLE_CLIENT_SECRET"] = _gsec
    os.makedirs(flask_app.config["UPLOAD_FOLDER"], exist_ok=True)
    try:
        gap_upload = flask_app.config.get("KNOWLEDGE_GAP_UPLOAD_FOLDER") or os.path.join(flask_app.config["UPLOAD_FOLDER"], "knowledge_gap")
        os.makedirs(gap_upload, exist_ok=True)
        os.makedirs(flask_app.config.get("RAG_VECTOR_STORE_PATH", os.path.join(flask_app.instance_path, "vector_store")), exist_ok=True)
    except Exception:
        pass

    # Private webcam recordings storage (outside static/; created on demand).
    try:
        os.makedirs(flask_app.config["RECORDING_STORAGE_DIR"], exist_ok=True)
    except Exception:
        pass

    # MySQL-over-TLS (Aiven CA via MYSQL_SSL_CA) must be in the config
    # before db.init_app() creates the SQLAlchemy engine.
    _apply_mysql_ssl_config(flask_app)
    db.init_app(flask_app)
    migrate.init_app(flask_app, db)
    login_manager.init_app(flask_app)
    csrf.init_app(flask_app)
    oauth.init_app(flask_app)
    _register_google_oauth(flask_app)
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
    from app.routes.knowledge_gap import bp as knowledge_gap_bp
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
    flask_app.register_blueprint(knowledge_gap_bp)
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
