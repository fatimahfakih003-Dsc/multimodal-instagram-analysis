
from apify_client import ApifyClient
from decimal import Decimal
import pandas as pd


class InstagramScraper:
    """Collect Instagram reel metadata using Apify."""

    def __init__(self, token: str):
        self.client = ApifyClient(token)
        self.actor_id = "apify/instagram-reel-scraper"

    def scrape_reels(self, urls: list[str]) -> pd.DataFrame:
        """Scrape metadata from Instagram reel URLs."""

        run_input = {
            "username": urls,
            "includeTranscript": False,
            "includeDownloadedVideo": False,
            "includeSharesCount": False
        }

        run = self.client.actor(self.actor_id).call(
            run_input=run_input,
            max_total_charge_usd=Decimal("0.10")
        )

        return self.get_dataset(run.default_dataset_id)

    def get_dataset(self, dataset_id: str) -> pd.DataFrame:
        """Retrieve an existing Apify dataset."""

        items = list(
            self.client.dataset(dataset_id).iterate_items()
        )

        return pd.DataFrame(items)
