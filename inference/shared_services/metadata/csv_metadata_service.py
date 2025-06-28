import pandas as pd
from typing import Dict

from inference.shared_services.metadata.service import MetadataService


class CsvMetadataService(MetadataService):
    def __init__(self, csv_path: str, id_column: str = "movieId"):
        """
        csv_path: Path to a CSV file containing enriched movie metadata
        id_column: Column used as the unique item identifier (default: 'movieId')
        """
        self.df = pd.read_csv(csv_path)
        self.df[id_column] = self.df[id_column].astype(str)  # Ensure string keys
        self.item_map: Dict[str, dict] = self.df.set_index(id_column).to_dict(orient="index")

    def get(self, item_id: str) -> Dict:
        """
        Returns metadata for a given item ID. Returns empty dict if not found.
        """
        return self.item_map.get(item_id, {})
