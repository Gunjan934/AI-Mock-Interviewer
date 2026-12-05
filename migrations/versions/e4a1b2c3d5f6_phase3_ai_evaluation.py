"""Phase 3: AI answer evaluation fields

Revision ID: e4a1b2c3d5f6
Revises: d91a3c7e2f04
Create Date: 2026-11-07

Adds nullable/defaulted columns to answer_evaluations for ai_v1 multi-
dimensional rubric scores and structured feedback. Existing baseline_v1
rows remain valid.
"""
from alembic import op
import sqlalchemy as sa


revision = 'e4a1b2c3d5f6'
down_revision = 'd91a3c7e2f04'
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table('answer_evaluations', schema=None) as batch_op:
        batch_op.add_column(sa.Column('correctness', sa.Float(), nullable=True))
        batch_op.add_column(sa.Column('clarity', sa.Float(), nullable=True))
        batch_op.add_column(sa.Column('practical_understanding', sa.Float(), nullable=True))
        batch_op.add_column(sa.Column('details', sa.JSON(), nullable=True))


def downgrade():
    with op.batch_alter_table('answer_evaluations', schema=None) as batch_op:
        batch_op.drop_column('details')
        batch_op.drop_column('practical_understanding')
        batch_op.drop_column('clarity')
        batch_op.drop_column('correctness')
