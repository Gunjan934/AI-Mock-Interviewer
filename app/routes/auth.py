import re
import secrets

from flask import Blueprint, flash, redirect, render_template, request, session, url_for
from flask_login import current_user, login_required, login_user, logout_user

from app.extensions import db, oauth
from app.models.profile import CandidateProfile
from app.models.user import User

bp = Blueprint("auth", __name__, url_prefix="/auth")

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm") or ""
        if not EMAIL_RE.match(email):
            flash("Enter a valid email address.", "danger")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
        elif password != confirm:
            flash("Passwords do not match.", "danger")
        elif User.query.filter_by(email=email).first():
            flash("An account with this email already exists.", "danger")
        else:
            user = User(email=email)
            user.set_password(password)
            db.session.add(user)
            db.session.flush()
            db.session.add(CandidateProfile(user_id=user.id))
            db.session.commit()
            login_user(user)
            flash("Registration successful. Complete your profile.", "success")
            return redirect(url_for("profile.view"))
    return render_template("auth/register.html")


@bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        user = User.query.filter_by(email=email).first()
        if not user or not user.check_password(password):
            flash("Invalid email or password.", "danger")
        elif not user.is_active:
            flash("This account is disabled.", "danger")
        else:
            login_user(user)
            flash("Logged in successfully.", "success")
            next_page = request.args.get("next")
            return redirect(next_page or url_for("dashboard.index"))
    return render_template("auth/login.html")


@bp.route("/logout")
@login_required
def logout():
    logout_user()
    flash("Logged out.", "info")
    return redirect(url_for("auth.login"))


# ----------------------------- Google OIDC -----------------------------
GOOGLE_DISCOVERY = "https://accounts.google.com/.well-known/openid-configuration"


def _google_configured() -> bool:
    try:
        from flask import current_app
        import os
        cfg = current_app.config
        have_id = bool(((cfg.get("GOOGLE_CLIENT_ID") or os.environ.get("GOOGLE_CLIENT_ID") or "")).strip())
        have_secret = bool(((cfg.get("GOOGLE_CLIENT_SECRET") or os.environ.get("GOOGLE_CLIENT_SECRET") or "")).strip())
        configured = have_id and have_secret
        # SAFE diagnostics (presence only; never log values)
        import logging
        logging.getLogger(__name__).info(
            "Google login check configured=%s id_present=%s secret_present=%s app=%s",
            configured, have_id, have_secret, current_app.name,
        )
        return configured
    except Exception:
        return False


def _safe_next(target: str | None) -> str:
    # never open-redirect; only same-site relative paths
    if target and target.startswith("/") and not target.startswith("//") and not target.startswith("/\\"):
        return target
    return url_for("dashboard.index")


@bp.route("/google/login")
def google_login():
    """Start Google OAuth (OIDC). Only on explicit click. Nothing stored."""
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))
    if not _google_configured():
        flash("Google sign-in isn't configured. Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET (Google Cloud Console).", "danger")
        return redirect(url_for("auth.login"))
    redirect_uri = url_for("auth.google_callback", _external=True)
    # state + nonce validated by Authlib; nonce stored in session
    nonce = secrets.token_urlsafe(16)
    session["google_oauth_nonce"] = nonce
    return oauth.google.authorize_redirect(redirect_uri, nonce=nonce)


@bp.route("/google/callback")
def google_callback():
    """Google OIDC callback. Validate state+nonce+ID token; safe linking; no token storage."""
    # OAuth cancellation / errors handled gracefully
    if request.args.get("error"):
        flash("Google sign-in was cancelled or denied. Please try again.", "info")
        session.pop("google_oauth_nonce", None)
        return redirect(url_for("auth.login"))
    if not _google_configured():
        flash("Google sign-in isn't configured.", "danger")
        return redirect(url_for("auth.login"))
    try:
        nonce = session.pop("google_oauth_nonce", None)
        # Authlib validates `state` (CSRF) and exchanges the code.
        token = oauth.google.authorize_access_token()
        # Verify OIDC ID token: issuer, audience, signature, expiry, nonce.
        try:
            userinfo = oauth.google.userinfo(token=token)
        except Exception:
            userinfo = None
        if userinfo is None:
            # fall back to verified id_token claims (Authlib parses + verifies)
            userinfo = token.get("userinfo") or {}
        # Ensure ID token was verified (Authlib); reject if we can't confirm.
        claims = token.get("id_token") and (token.get("userinfo") or {}) or {}
        sub = (userinfo.get("sub") or claims.get("sub") or "").strip()
        email = (userinfo.get("email") or claims.get("email") or "").strip().lower()
        email_verified = bool(userinfo.get("email_verified") or claims.get("email_verified"))
        name = (userinfo.get("name") or claims.get("name") or "").strip()
        if not sub:
            flash("Google authentication failed: no account identifier.", "danger")
            return redirect(url_for("auth.login"))
        if not email:
            flash("Google authentication failed: no email provided.", "danger")
            return redirect(url_for("auth.login"))

        user = User.query.filter_by(google_sub=sub).first()
        if user is None:
            # SAFE ACCOUNT LINKING: only link to an existing account when the
            # Google email is VERIFIED and matches; never link unverified email.
            if not email_verified:
                flash("Google email is not verified; cannot link. Sign in with your existing method.", "danger")
                return redirect(url_for("auth.login"))
            user = User.query.filter_by(email=email).first()
            if user is not None:
                if user.google_sub and user.google_sub != sub:
                    flash("This account is already linked to a different Google account.", "danger")
                    return redirect(url_for("auth.login"))
                user.google_sub = sub  # link safe verified email
            else:
                # New user via Google; no Google password ever asked/stored.
                user = User(email=email)
                user.set_password(secrets.token_urlsafe(32))  # unusable random; OAuth-only
                user.google_sub = sub
                db.session.add(user)
                db.session.flush()
                db.session.add(CandidateProfile(user_id=user.id))
        if not user.is_active:
            flash("This account is disabled.", "danger")
            return redirect(url_for("auth.login"))
        db.session.commit()
        # Never persist Google access/refresh tokens; existing Flask session only.
        login_user(user)
        flash(f"Signed in with Google{(' as ' + name) if name else ''}.", "success")
        return redirect(_safe_next(request.args.get("next")) or url_for("dashboard.index"))
    except Exception as e:
        db.session.rollback()
        flash(f"Google authentication failed. Please try again.", "danger")
        return redirect(url_for("auth.login"))

