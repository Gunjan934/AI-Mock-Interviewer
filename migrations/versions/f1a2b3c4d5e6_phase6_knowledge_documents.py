"""Phase 6: knowledge base documents for RAG

Revision ID: f1a2b3c4d5e6
Revises: e4a1b2c3d5f6
Create Date: 2026-11-11

Adds knowledge_documents table for uploaded RAG reference materials and
processing state. Vector embeddings are stored in ChromaDB, not in SQLAlchemy.
"""
from alembic import op
import sqlalchemy as sa


revision = 'f1a2b3c4d5e6'
down_revision = 'e4a1b2c3d5f6'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        'knowledge_documents',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('filename', sa.String(length=255), nullable=False),
        sa.Column('original_filename', sa.String(length=255), nullable=False),
        sa.Column('file_type', sa.String(length=32), nullable=False),
        sa.Column('file_size', sa.Integer(), nullable=False),
        sa.Column('mime_type', sa.String(length=128), nullable=True),
        sa.Column('collection', sa.String(length=128), nullable=True),
        sa.Column('processing_status', sa.String(length=32), nullable=True),
        sa.Column('total_pages', sa.Integer(), nullable=True),
        sa.Column('total_chunks', sa.Integer(), nullable=True),
        sa.Column('embedding_model', sa.String(length=255), nullable=True),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.Column('updated_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['user_id'], ['users.id']),
        sa.PrimaryKeyConstraint('id')
    )
    with op.batch_alter_table('knowledge_documents', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_knowledge_documents_user_id'), ['user_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_knowledge_documents_collection'), ['collection'], unique=False)
        batch_op.create_index(batch_op.f('ix_knowledge_documents_processing_status'), ['processing_status'], unique=False)


def downgrade():
    with op.batch_alter_table('knowledge_documents', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_knowledge_documents_processing_status'))
        batch_op.drop_index(batch_op.f('ix_knowledge_documents_collection'))
        batch_op.drop_index(batch_op.f('ix_knowledge_documents_user_id'))
    op.drop_table('knowledge_documents')
