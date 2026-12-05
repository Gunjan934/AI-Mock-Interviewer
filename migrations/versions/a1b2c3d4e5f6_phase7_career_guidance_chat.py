"""Phase 7: career guidance chatbot conversations

Revision ID: a1b2c3d4e5f6
Revises: f1a2b3c4d5e6
Create Date: 2026-11-17

Adds career_conversations and career_messages. No existing table, migration or
historical record is modified. Both new tables are reversible via downgrade().
"""
from alembic import op
import sqlalchemy as sa


revision = 'a1b2c3d4e5f6'
down_revision = 'f1a2b3c4d5e6'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        'career_conversations',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('title', sa.String(length=200), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.Column('updated_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(
            ['user_id'], ['users.id'],
            name='fk_career_conversations_user_id',
            ondelete='CASCADE',
        ),
        sa.PrimaryKeyConstraint('id'),
    )
    # Composite index only: user_id is the leftmost column, so no separate
    # single-column index is created (FK lookup is already covered).
    op.create_index(
        'ix_career_conversations_user_updated',
        'career_conversations',
        ['user_id', 'updated_at'],
        unique=False,
    )

    op.create_table(
        'career_messages',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('conversation_id', sa.Integer(), nullable=False),
        sa.Column('role', sa.String(length=16), nullable=False),
        sa.Column('content', sa.Text(), nullable=False),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(
            ['conversation_id'], ['career_conversations.id'],
            name='fk_career_messages_conversation_id',
            ondelete='CASCADE',
        ),
        sa.CheckConstraint(
            "role IN ('user', 'assistant')",
            name='ck_career_messages_role',
        ),
        sa.PrimaryKeyConstraint('id'),
    )
    # Composite index only: conversation_id is the leftmost column.
    op.create_index(
        'ix_career_messages_conversation_id',
        'career_messages',
        ['conversation_id', 'id'],
        unique=False,
    )


def downgrade():
    # MySQL uses these composite indexes to enforce the foreign keys and refuses
    # to drop an index that is still needed (error 1553). Dropping each table
    # removes its own index; child table first so the parent FK is released.
    op.drop_table('career_messages')
    op.drop_table('career_conversations')
