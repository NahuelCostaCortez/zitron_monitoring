"""Simple Markdown report generation utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence


@dataclass
class ReportSection:
    """Represent a logical block inside a report."""

    title: str
    content: str

    def to_markdown(self) -> str:
        body = self.content.strip()
        if not body:
            body = "_(sin contenido)_"
        return f"## {self.title}\n\n{body}\n"


@dataclass
class ReportBuilder:
    """Compose markdown reports from structured sections."""

    title: str
    author: str = "Zitron Monitoring"
    sections: list[ReportSection] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)

    def add_section(self, title: str, content: str) -> None:
        self.sections.append(ReportSection(title=title, content=content))

    def extend(self, sections: Iterable[ReportSection]) -> None:
        self.sections.extend(sections)

    def to_markdown(self) -> str:
        header = f"# {self.title}\n\nGenerado por {self.author} el {self.created_at.strftime('%Y-%m-%d %H:%M UTC')}\n\n"
        return header + "\n".join(section.to_markdown() for section in self.sections)

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_markdown(), encoding="utf-8")
        return target
