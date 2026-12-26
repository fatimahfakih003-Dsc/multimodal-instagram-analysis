"""Team runner interface for Zeinab's Task 1.1 analyzer."""
from pathlib import Path


class TextAnalyzer:
    def run(self, comments: Path, output: Path):
        """Generate predictions, the sentiment chart and entity rankings."""
        from .analyzer import AnalyzerConfig, run_analysis

        return run_analysis(comments, output, AnalyzerConfig())
