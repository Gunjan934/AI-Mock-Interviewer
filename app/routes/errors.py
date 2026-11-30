from flask import Blueprint, render_template

bp = Blueprint("errors", __name__)


@bp.app_errorhandler(400)
def bad_request(e):
    return render_template("errors/error.html", code=400, message="Bad request."), 400


@bp.app_errorhandler(401)
def unauthorized(e):
    return render_template("errors/error.html", code=401, message="Login required."), 401


@bp.app_errorhandler(403)
def forbidden(e):
    return render_template("errors/error.html", code=403, message="Forbidden."), 403


@bp.app_errorhandler(404)
def not_found(e):
    return render_template("errors/error.html", code=404, message="Page not found."), 404


@bp.app_errorhandler(409)
def conflict(e):
    return render_template("errors/error.html", code=409, message="Conflict."), 409


@bp.app_errorhandler(422)
def unprocessable(e):
    return render_template("errors/error.html", code=422, message="Unprocessable input."), 422


@bp.app_errorhandler(413)
def too_large(e):
    return render_template("errors/error.html", code=413, message="File too large (max 5 MB)."), 413


@bp.app_errorhandler(500)
def server_error(e):
    return render_template("errors/error.html", code=500, message="Something went wrong."), 500
