"""record servings; allow attempts without a move

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-21

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Null when time ran out without a move.
NULLABLE = {
    "move_uci": sa.String(length=5),
    "played_win_pct": sa.Double(),
    "loss_win_pct": sa.Double(),
    "graded_by": sa.String(length=10),
}


def upgrade() -> None:
    # serving_id is required, so existing attempts could not be kept. No app version before
    # this one stored any. Check first: SQLite does not roll back a half-done migration.
    if op.get_bind().scalar(sa.text("SELECT COUNT(*) FROM attempts")):
        raise RuntimeError("attempts is not empty; assign a serving to each attempt first")
    op.create_table(
        "servings",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("position_id", sa.String(length=32), nullable=False),
        sa.Column("tc_class", sa.String(length=20), nullable=False),
        sa.Column("target_rating", sa.Integer(), nullable=False),
        sa.Column("budget_model", sa.String(length=20), nullable=False),
        sa.Column("strictness", sa.String(length=10), nullable=False),
        sa.Column("budget_s", sa.Double(), nullable=False),
        sa.Column("mode", sa.String(length=20), nullable=False),
        sa.Column("propensity", sa.Double(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["position_id"], ["positions.id"]),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_servings_seen", "servings", ["user_id", "position_id"])
    with op.batch_alter_table("attempts") as batch_op:
        batch_op.add_column(sa.Column("serving_id", sa.Integer(), nullable=False))
        batch_op.create_unique_constraint("uq_attempts_serving_id", ["serving_id"])
        batch_op.create_foreign_key("fk_attempts_serving_id", "servings", ["serving_id"], ["id"])
        for name, type_ in NULLABLE.items():
            batch_op.alter_column(name, existing_type=type_, nullable=True)


def downgrade() -> None:
    with op.batch_alter_table("attempts") as batch_op:
        for name, type_ in NULLABLE.items():
            batch_op.alter_column(name, existing_type=type_, nullable=False)
        batch_op.drop_constraint("fk_attempts_serving_id", type_="foreignkey")
        batch_op.drop_constraint("uq_attempts_serving_id", type_="unique")
        batch_op.drop_column("serving_id")
    op.drop_table("servings")
