"""Optional Instagram collection. Importing this module never contacts Apify."""
import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from apify_client import ApifyClient
from decimal import Decimal
import pandas as pd


class InstagramScraper:
    """Collect Instagram reel metadata using Apify."""

    def __init__(self, token: str | None = None):
        load_dotenv(ROOT / ".env")
        token = token or os.getenv("APIFY_TOKEN")
        if not token:
            raise ValueError("Set APIFY_TOKEN in the local .env file first.")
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

ROOT = Path(__file__).resolve().parents[2]

REELS = {
    "DaDchexobix": "R001",
    "DZp2KC3oR_9": "R002",
    "DR-We8riPD4": "R003",
    "DSAzuh6iCch": "R004",
    "DSId-uVCERs": "R005",
    "DSX2Nh1iJQz": "R006"
}

# Zeinab's eight public posts, without sharing parameters.
COMMENT_POSTS = [
    "DYXo_I9NXGn", "DhQjCuQt7KH", "Ddt40gJtVjt", "DWrlLp_jWJy",
    "DUYpW_VDZ0X", "DLc6VvnMB2C", "C9xQhBdML0S", "C-smd09Mpn4",
]


def collect_comments(raw_dir: Path = ROOT / "data/raw") -> Path:
    """Save one Apify run separately so earlier raw exports stay intact."""
    client = InstagramScraper().client
    urls = [f"https://www.instagram.com/reel/{code}/" for code in COMMENT_POSTS]
    run = client.actor("automly/instagram-comments-scraper").call(
        run_input={"postUrls": urls, "resultsLimit": 1200}
    )
    if not run or not run.default_dataset_id:
        raise RuntimeError("The comment actor returned no dataset.")
    items = list(client.dataset(run.default_dataset_id).iterate_items())
    if not items:
        raise RuntimeError("The comment actor returned no comments.")
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"comments_{run.id}.json"
    with path.open("x", encoding="utf-8") as file:
        json.dump(items, file, ensure_ascii=False, indent=2)
    print(f"Saved {len(items)} raw records to {path}")
    return path


def download(url: str, path: Path) -> None:
    """Save a complete file without replacing an existing sample."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, timeout=60) as response:
        response.raise_for_status()
        path.write_bytes(response.content)


def collect_reels():
    """Keep the original five selected IDs even if Apify returns a different order."""
    urls = [f"https://www.instagram.com/reel/{code}/" for code in REELS]
    data = InstagramScraper().scrape_reels(urls)
    data["reel_id"] = data["shortCode"].map(REELS)
    folder = ROOT / "data"
    folder.mkdir(exist_ok=True)
    data.to_csv(folder / "reels_metadata.csv", index=False)
    for row in data.itertuples():
        if row.shortCode in REELS and REELS[row.shortCode] != "R006":
            download(row.videoUrl, folder / "videos" / f"{row.reel_id}.mp4")
    return data.reindex(columns=["reel_id", "videoDuration"])


def collect_images(page: str):
    """Collect photos from one agreed public Instagram page."""
    folder = ROOT / "data/images"
    if folder.exists() and any(item.name != ".gitkeep" for item in folder.iterdir()):
        raise FileExistsError("Use an empty data/images folder to avoid mixed IDs.")
    client = InstagramScraper().client
    run = client.actor("apify/instagram-scraper").call(run_input={
        "directUrls": [page], "resultsType": "posts", "resultsLimit": 40
    })
    count = 0
    for post in client.dataset(run.default_dataset_id).iterate_items():
        if post.get("type") == "Video":
            continue
        for url in post.get("images") or [post.get("displayUrl")]:
            if url:
                download(url, folder / f"img_{count + 1:03d}.jpg")
                count += 1
    return count
