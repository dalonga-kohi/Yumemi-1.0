from dataclasses import dataclass

from yumemi.config import DataConfig
from yumemi.data.context import SourceContext
from yumemi.data.pipeline.layout import DatasetLayout


@dataclass(frozen=True, slots=True)
class StageContext:
    config: DataConfig
    layout: DatasetLayout
    source: SourceContext
    force: bool = False
