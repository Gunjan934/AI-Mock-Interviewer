"""Phase 2: AI question metadata (ai_mode/ai_model/source/ai_metadata)

Revision ID: b8c2e1a4f3d5
Revises: 7d81445e96fa
Create Date: 2026-11-06

Adds nullable/defaulted columns only; existing rows and interview history are
untouched (backward compatible).
"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'b8c2e1a4f3d5'
down_revision = '7d81445e96fa'
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table('interview_sessions', schema=None) as batch_op:
        batch_op.add_column(sa.Column('ai_mode', sa.Boolean(), server_default=sa.false(), nullable=False))
        batch_op.add_column(sa.Column('ai_model', sa.String(length=128), nullable=True))

    with op.batch_alter_table('session_questions', schema=None) as batch_op:
        batch_op.add_column(sa.Column('source', sa.String(length=32), server_default='bank', nullable=False))
        batch_op.add_column(sa.Column('ai_metadata', sa.JSON(), nullable=True))


def downgrade():
    # SQLite batch mode copies the table; existing indexes are preserved
    # during the copy, so only the columns need to be dropped here.
    with op.batch_alter_table('session_questions', schema=None) as batch_op:
        batch_op.drop_column('ai_metadata')
        batch_op.drop_column('source')

    with op.batch_alter_table('interview_sessions', schema=None) as batch_op:
        batch_op.drop_column('ai_model')
        batch_op.drop_column('ai_mode')
