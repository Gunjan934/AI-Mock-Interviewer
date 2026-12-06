"""Interview Knowledge Gap Detector tables.

Revision ID: f7a8b9c0d1e2
Revises: d3e4f5a6b7c8
Create Date: 2026-12-06

Additive schema for the RAG-powered Knowledge Gap Detector. Seven new tables:
gap_analyses, gap_documents, gap_pages, gap_skills, gap_evidence,
gap_learning_topics, gap_questions.

The removed Knowledge Base tables (knowledge_documents, knowledge_pages) are
NOT dropped here: their data is preserved untouched and nothing in the
application reads it anymore.
"""
from alembic import op
import sqlalchemy as sa


revision = 'f7a8b9c0d1e2'
down_revision = 'd3e4f5a6b7c8'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        'gap_analyses',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('job_description_id', sa.Integer(), nullable=True),
        sa.Column('resume_id', sa.Integer(), nullable=True),
        sa.Column('title', sa.String(length=255), nullable=False),
        sa.Column('target_role', sa.String(length=255), nullable=False),
        sa.Column('job_description_text', sa.Text(), nullable=False),
        sa.Column('status', sa.String(length=32), nullable=False),
        sa.Column('readiness_score', sa.Float(), nullable=True),
        sa.Column('requirement_count', sa.Integer(), nullable=False),
        sa.Column('strong_count', sa.Integer(), nullable=False),
        sa.Column('partial_count', sa.Integer(), nullable=False),
        sa.Column('needs_verification_count', sa.Integer(), nullable=False),
        sa.Column('not_demonstrated_count', sa.Integer(), nullable=False),
        sa.Column('summary', sa.Text(), nullable=False),
        sa.Column('error_message', sa.Text(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.Column('updated_at', sa.DateTime(), nullable=False),
        sa.Column('completed_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['job_description_id'], ['job_descriptions.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['resume_id'], ['resumes.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    with op.batch_alter_table('gap_analyses', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_gap_analyses_user_id'), ['user_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_gap_analyses_status'), ['status'], unique=False)
        batch_op.create_index('ix_gap_analyses_user_created', ['user_id', 'created_at'], unique=False)

    op.create_table(
        'gap_documents',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('analysis_id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('filename', sa.String(length=255), nullable=False),
        sa.Column('original_filename', sa.String(length=255), nullable=False),
        sa.Column('file_type', sa.String(length=32), nullable=False),
        sa.Column('mime_type', sa.String(length=128), nullable=False),
        sa.Column('file_size', sa.Integer(), nullable=False),
        sa.Column('document_type', sa.String(length=32), nullable=False),
        sa.Column('total_pages', sa.Integer(), nullable=False),
        sa.Column('total_chunks', sa.Integer(), nullable=False),
        sa.Column('processing_status', sa.String(length=32), nullable=False),
        sa.Column('error_message', sa.Text(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['analysis_id'], ['gap_analyses.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    with op.batch_alter_table('gap_documents', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_gap_documents_analysis_id'), ['analysis_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_gap_documents_user_id'), ['user_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_gap_documents_document_type'), ['document_type'], unique=False)

    op.create_table(
        'gap_pages',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('document_id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('page_number', sa.Integer(), nullable=False),
        sa.Column('section', sa.String(length=255), nullable=True),
        sa.Column('original_text', sa.Text(), nullable=False),
        sa.Column('extraction_status', sa.String(length=32), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['document_id'], ['gap_documents.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    with op.batch_alter_table('gap_pages', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_gap_pages_document_id'), ['document_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_gap_pages_user_id'), ['user_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_gap_pages_page_number'), ['page_number'], unique=False)

    op.create_table(
        'gap_skills',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('analysis_id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('skill', sa.String(length=255), nullable=False),
        sa.Column('category', sa.String(length=64), nullable=False),
        sa.Column('importance', sa.String(length=16), nullable=False),
        sa.Column('kind', sa.String(length=16), nullable=False),
        sa.Column('status', sa.String(length=32), nullable=False),
        sa.Column('score', sa.Float(), nullable=False),
        sa.Column('evidence_count', sa.Integer(), nullable=False),
        sa.Column('evidence_summary', sa.Text(), nullable=False),
        sa.Column('gap_reason', sa.Text(), nullable=False),
        sa.Column('why_it_matters', sa.Text(), nullable=False),
        sa.Column('learn_recommendation', sa.Text(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['analysis_id'], ['gap_analyses.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    with op.batch_alter_table('gap_skills', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_gap_skills_analysis_id'), ['analysis_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_gap_skills_user_id'), ['user_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_gap_skills_status'), ['status'], unique=False)

    op.create_table(
        'gap_evidence',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('skill_id', sa.Integer(), nullable=False),
        sa.Column('document_id', sa.Integer(), nullable=True),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('page_number', sa.Integer(), nullable=True),
        sa.Column('section', sa.String(length=255), nullable=True),
        sa.Column('excerpt', sa.Text(), nullable=False),
        sa.Column('similarity', sa.Float(), nullable=True),
        sa.Column('match_type', sa.String(length=16), nullable=False),
        sa.Column('document_name', sa.String(length=255), nullable=False),
        sa.Column('document_type', sa.String(length=32), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['document_id'], ['gap_documents.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['skill_id'], ['gap_skills.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    with op.batch_alter_table('gap_evidence', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_gap_evidence_skill_id'), ['skill_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_gap_evidence_user_id'), ['user_id'], unique=False)

    op.create_table(
        'gap_learning_topics',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('analysis_id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('skill_id', sa.Integer(), nullable=True),
        sa.Column('order_index', sa.Integer(), nullable=False),
        sa.Column('priority', sa.String(length=16), nullable=False),
        sa.Column('topic', sa.String(length=255), nullable=False),
        sa.Column('why_it_matters', sa.Text(), nullable=False),
        sa.Column('concepts', sa.JSON(), nullable=False),
        sa.Column('exercise', sa.Text(), nullable=False),
        sa.Column('expected_outcome', sa.Text(), nullable=False),
        sa.Column('related_questions', sa.JSON(), nullable=False),
        sa.Column('completed', sa.Boolean(), nullable=False),
        sa.Column('completed_at', sa.DateTime(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['analysis_id'], ['gap_analyses.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['skill_id'], ['gap_skills.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    with op.batch_alter_table('gap_learning_topics', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_gap_learning_topics_analysis_id'), ['analysis_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_gap_learning_topics_user_id'), ['user_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_gap_learning_topics_priority'), ['priority'], unique=False)

    op.create_table(
        'gap_questions',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('analysis_id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('skill_id', sa.Integer(), nullable=True),
        sa.Column('skill', sa.String(length=255), nullable=False),
        sa.Column('question', sa.Text(), nullable=False),
        sa.Column('difficulty', sa.String(length=32), nullable=False),
        sa.Column('rationale', sa.Text(), nullable=False),
        sa.Column('source', sa.String(length=16), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['analysis_id'], ['gap_analyses.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['skill_id'], ['gap_skills.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    with op.batch_alter_table('gap_questions', schema=None) as batch_op:
        batch_op.create_index(batch_op.f('ix_gap_questions_analysis_id'), ['analysis_id'], unique=False)
        batch_op.create_index(batch_op.f('ix_gap_questions_user_id'), ['user_id'], unique=False)


def downgrade():
    with op.batch_alter_table('gap_questions', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_gap_questions_user_id'))
        batch_op.drop_index(batch_op.f('ix_gap_questions_analysis_id'))
    op.drop_table('gap_questions')

    with op.batch_alter_table('gap_learning_topics', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_gap_learning_topics_priority'))
        batch_op.drop_index(batch_op.f('ix_gap_learning_topics_user_id'))
        batch_op.drop_index(batch_op.f('ix_gap_learning_topics_analysis_id'))
    op.drop_table('gap_learning_topics')

    with op.batch_alter_table('gap_evidence', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_gap_evidence_user_id'))
        batch_op.drop_index(batch_op.f('ix_gap_evidence_skill_id'))
    op.drop_table('gap_evidence')

    with op.batch_alter_table('gap_skills', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_gap_skills_status'))
        batch_op.drop_index(batch_op.f('ix_gap_skills_user_id'))
        batch_op.drop_index(batch_op.f('ix_gap_skills_analysis_id'))
    op.drop_table('gap_skills')

    with op.batch_alter_table('gap_pages', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_gap_pages_page_number'))
        batch_op.drop_index(batch_op.f('ix_gap_pages_user_id'))
        batch_op.drop_index(batch_op.f('ix_gap_pages_document_id'))
    op.drop_table('gap_pages')

    with op.batch_alter_table('gap_documents', schema=None) as batch_op:
        batch_op.drop_index(batch_op.f('ix_gap_documents_document_type'))
        batch_op.drop_index(batch_op.f('ix_gap_documents_user_id'))
        batch_op.drop_index(batch_op.f('ix_gap_documents_analysis_id'))
    op.drop_table('gap_documents')

    with op.batch_alter_table('gap_analyses', schema=None) as batch_op:
        batch_op.drop_index('ix_gap_analyses_user_created')
        batch_op.drop_index(batch_op.f('ix_gap_analyses_status'))
        batch_op.drop_index(batch_op.f('ix_gap_analyses_user_id'))
    op.drop_table('gap_analyses')
