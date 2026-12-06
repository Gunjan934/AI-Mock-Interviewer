"""users.google_sub for safe Google OIDC account linking"""
from alembic import op
import sqlalchemy as sa

revision = "d3e4f5a6b7c8"
down_revision = "c2d3e4f5a6b7"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("users", sa.Column("google_sub", sa.String(length=255), nullable=True))
    try:
        op.create_index("ix_users_google_sub", "users", ["google_sub"], unique=True)
    except Exception:
        pass


def downgrade():
    try:
        op.drop_index("ix_users_google_sub", table_name="users")
    except Exception:
        pass
    op.drop_column("users", "google_sub")
