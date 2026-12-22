"""budgets and human moves of single positions

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-21

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # With the id, the index alone answers which positions can be served.
    op.drop_index("ix_positions_serving", "positions")
    op.create_index(
        "ix_positions_serving", "positions", ["active", "category", "source_rating", "id"]
    )
    op.create_table(
        "rating_grids",
        sa.Column("name", sa.String(length=20), nullable=False),
        sa.Column("ratings", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("name"),
    )
    op.create_table(
        "position_budgets",
        sa.Column("model", sa.String(length=20), nullable=False),
        sa.Column("position_id", sa.String(length=32), nullable=False),
        sa.Column("tc_class", sa.String(length=20), nullable=False),
        sa.Column("budget_s", sa.JSON(), nullable=False),
        sa.Column("budget_strict_s", sa.JSON(), nullable=False),
        sa.Column("solve_rate", sa.JSON(), nullable=False),
        sa.Column("eligible_from", sa.Integer(), nullable=False),
        sa.Column("eligible_to", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["position_id"], ["positions.id"]),
        sa.PrimaryKeyConstraint("model", "position_id", "tc_class"),
    )
    op.create_index(
        "ix_position_budgets_eligible",
        "position_budgets",
        ["model", "tc_class", "position_id", "eligible_from", "eligible_to"],
    )
    op.create_table(
        "position_moves",
        sa.Column("position_id", sa.String(length=32), nullable=False),
        sa.Column("shares", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(["position_id"], ["positions.id"]),
        sa.PrimaryKeyConstraint("position_id"),
    )


def downgrade() -> None:
    op.drop_table("position_moves")
    op.drop_table("position_budgets")
    op.drop_table("rating_grids")
    op.drop_index("ix_positions_serving", "positions")
    op.create_index("ix_positions_serving", "positions", ["active", "category", "source_rating"])
