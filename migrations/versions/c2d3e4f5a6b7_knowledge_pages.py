"""knowledge_pages table (page-level source provenance)

Revision ID: c2d3e4f5a6b7
Revises: b1c2d3e4f5a6
"""
from alembic import op
import sqlalchemy as sa

revision = "c2d3e4f5a6b7"
down_revision = "b1c2d3e4f5a6"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "knowledge_pages",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("document_id", sa.Integer(), sa.ForeignKey("knowledge_documents.id"), nullable=False, index=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False, index=True),
        sa.Column("page_number", sa.Integer(), nullable=False, default=1, index=True),
        sa.Column("source_page_index", sa.Integer(), nullable=True),
        sa.Column("printed_page_number", sa.String(length=32), nullable=True),
        sa.Column("section", sa.String(length=255), nullable=True),
        sa.Column("original_filename", sa.String(length=255), nullable=False, server_default=""),
        sa.Column("file_type", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("original_text", sa.Text(), nullable=False),
        sa.Column("extraction_status", sa.String(length=32), nullable=False, server_default="EXTRACTED"),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_knowledge_pages_document_page", "knowledge_pages", ["document_id", "page_number"])


def downgrade():
    op.drop_index("ix_knowledge_pages_document_page", table_name="knowledge_pages")
    op.drop_table("knowledge_pages")
