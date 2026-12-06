"""Resume Management: actual PDF preview, three-dot menu, safe delete, rename."""
import io

from app.extensions import db
from app.models.resume import Resume, ResumeFact
from tests.conftest import register


def _pdf():
    return (b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
            b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
            b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
            b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
            b"4 0 obj<</Length 20>>stream\nBT /F1 12 Tf 72 720 Td (hi) Tj ET\nendstream\nendobj\n"
            b"trailer<</Root 1 0 R>>\n%%EOF")


def _upload(client, name="resume.pdf"):
    return client.post("/resume/", data={"resume": (io.BytesIO(_pdf()), name)},
                       content_type="multipart/form-data", follow_redirects=True)


def test_three_dot_and_preview_markup(client, app, tmp_path):
    register(client)
    _upload(client)
    html = client.get("/resume/").get_data(as_text=True)
    assert "rp-preview-trigger" in html
    assert "ih-kebab" in html
    assert "View Resume" in html and "Rename" in html and "Delete" in html
    assert "rp-dialog" in html and "rpFrame" in html
    # actual PDF route, not a static public URL
    assert "/file" in html
    assert "uploads/" not in html


def test_actual_pdf_served_privately(client, app):
    register(client)
    _upload(client)
    with app.app_context():
        rid = Resume.query.first().id
    rv = client.get(f"/resume/{rid}/file")
    assert rv.status_code == 200
    assert rv.headers["Content-Type"].startswith("application/pdf")
    assert rv.data.startswith(b"%PDF")
    # unauthenticated cannot access
    client.get("/auth/logout")
    assert client.get(f"/resume/{rid}/file").status_code in (302, 401)


def test_pdf_isolation(client, app):
    register(client)
    _upload(client)
    with app.app_context():
        rid = Resume.query.first().id
    client.get("/auth/logout")
    register(client, email="other@example.com", password="secret123")
    assert client.get(f"/resume/{rid}/file").status_code == 404
    assert client.post(f"/resume/{rid}/delete", json={}).status_code == 404
    assert client.post(f"/resume/{rid}/rename", json={"filename": "x"}).status_code == 404


def test_delete_resume_safe(client, app, tmp_path):
    import os
    register(client)
    _upload(client, name="keep_other.pdf")
    _upload(client, name="delete_me.pdf")
    with app.app_context():
        rs = Resume.query.order_by(Resume.id).all()
        rid = rs[-1].id
        other_id = rs[0].id
        stored = db.session.get(Resume, rid).stored_filename
    stored_path = os.path.join(app.config["UPLOAD_FOLDER"], stored)
    assert os.path.exists(stored_path)
    rv = client.post(f"/resume/{rid}/delete", json={})
    assert rv.status_code == 200
    with app.app_context():
        assert db.session.get(Resume, rid) is None
        assert db.session.get(Resume, other_id) is not None     # other resumes unaffected
        assert ResumeFact.query.filter_by(resume_id=rid).count() == 0
    # stored file removed
    assert not os.path.exists(stored_path)


def test_rename_resume_if_supported(client, app):
    register(client)
    _upload(client)
    with app.app_context():
        rid = Resume.query.first().id
        stored = db.session.get(Resume, rid).stored_filename
    rv = client.post(f"/resume/{rid}/rename", json={"filename": "new_name"})
    assert rv.status_code == 200
    with app.app_context():
        r = db.session.get(Resume, rid)
        assert r.filename == "new_name.pdf"
        assert r.stored_filename == stored     # stored file not renamed

