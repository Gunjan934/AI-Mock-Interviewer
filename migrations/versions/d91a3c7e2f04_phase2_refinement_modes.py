"""Phase 2 refinement: AI interview mode + topic columns

Revision ID: d91a3c7e2f04
Revises: b8c2e1a4f3d5
Create Date: 2026-11-07

Adds two nullable interview_sessions columns (ai_interview_type, topic).
Existing rows are untouched (NULL = legacy bank session).
"""
from alembic import op
import sqlalchemy as sa


revision = 'd91a3c7e2f04'
down_revision = 'b8c2e1a4f3d5'
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table('interview_sessions', schema=None) as batch_op:
        batch_op.add_column(sa.Column('ai_interview_type', sa.String(length=16), nullable=True))
        batch_op.add_column(sa.Column('topic', sa.String(length=128), nullable=True))


def downgrade():
    with op.batch_alter_table('interview_sessions', schema=None) as batch_op:
        batch_op.drop_column('topic')
        batch_op.drop_column('ai_interview_type')
