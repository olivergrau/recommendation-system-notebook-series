from inference.shared_services.metadata.csv_metadata_service import CsvMetadataService
from inference.shared_services.metadata.service import MetadataService


def resolve_item_metadata_service(config: dict) -> MetadataService:
    """
    Factory method to resolve the user history service based on config.
    """
    source_type = config.get("type", "csv")
    
    if source_type == "csv":
        return CsvMetadataService(config["path"])
    
    raise ValueError(f"Unknown item metadata service type: {source_type}")
