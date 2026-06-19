"""Entity dataclasses used across extraction and scoring."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Entity:
    canonical: str
    entity_type: str
    surface: str
    evidence: str = ""


@dataclass
class EntitySet:
    geography: set[str] = field(default_factory=set)
    product_fine: set[str] = field(default_factory=set)
    product_coarse: set[str] = field(default_factory=set)
    measure: set[str] = field(default_factory=set)
    entities: list[Entity] = field(default_factory=list)

    def by_type(self, entity_type: str) -> set[str]:
        return getattr(self, entity_type)

    def all_types(self) -> tuple[str, ...]:
        return ("geography", "product_fine", "product_coarse", "measure")

    def add(self, entity: Entity) -> None:
        bucket = getattr(self, entity.entity_type)
        bucket.add(entity.canonical)
        self.entities.append(entity)

    def merge_weak_labels(self, other: EntitySet) -> EntitySet:
        merged = EntitySet(
            geography=set(self.geography | other.geography),
            product_fine=set(self.product_fine | other.product_fine),
            product_coarse=set(self.product_coarse | other.product_coarse),
            measure=set(self.measure | other.measure),
            entities=[*self.entities, *other.entities],
        )
        return merged

    def is_empty(self) -> bool:
        return not any(getattr(self, t) for t in self.all_types())
