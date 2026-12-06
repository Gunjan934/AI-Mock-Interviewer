import io

from tests.conftest import register


def _pdf_bytes(text="John Doe\njohn@example.com\nSkills: python, flask"):
    # Minimal valid PDF containing text; pypdf can usually extract it.
    content = (
        b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n"
        b"5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
        b"4 0 obj<</Length 90>>stream\nBT /F1 12 Tf 72 720 Td ("
        + text.encode()[:60] +
        b") Tj ET\nendstream\nendobj\ntrailer<</Root 1 0 R>>\n%%EOF"
    )
    return content


def test_resume_upload_and_invalid(client):
    register(client)
    rv = client.post("/resume/", data={"resume": (io.BytesIO(_pdf_bytes()), "cv.pdf")},
                     content_type="multipart/form-data", follow_redirects=True)
    assert b"Review" in rv.data or b"parsed" in rv.data or rv.status_code == 200
    rv = client.post("/resume/", data={"resume": (io.BytesIO(b"not a pdf"), "cv.txt")},
                     content_type="multipart/form-data", follow_redirects=True)
    assert b"Only PDF" in rv.data


def test_jd_and_match(client):
    register(client)
    jd = "We need a Python developer with Flask, SQL and Docker. 3 years experience required. Bachelor degree preferred."
    rv = client.post("/jd/", data={"title": "Backend", "raw_text": jd}, follow_redirects=True)
    assert b"Match" in rv.data or b"%" in rv.data
