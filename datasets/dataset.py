"""Compatibility alias for the historical dataset import path."""
from unistab.data import SequencePairDataset, read_input


class UniversalMutationDataset(SequencePairDataset):
    def __init__(self, csv_path):
        super().__init__(read_input(csv_path))
        self.df = self.frame
