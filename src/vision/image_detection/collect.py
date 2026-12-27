import os, requests
from apify_client import ApifyClient
from dotenv import load_dotenv

load_dotenv()  # reads your token from .env
client = ApifyClient(os.getenv("APIFY_TOKEN"))

# ask Apify for the latest posts of one page
run = client.actor("apify/instagram-scraper").call(run_input={
    "directUrls": ["https://www.instagram.com/beirutheritage/"],
    "resultsType": "posts",
    "resultsLimit": 40,
})

os.makedirs("data/images", exist_ok=True)
count = 0
failed = 0
for post in client.dataset(run.default_dataset_id).iterate_items():
    if post.get("type") == "Video":
        continue  # skip reels
    # a carousel has a list of photos, a single post has one
    links = post.get("images") or [post.get("displayUrl")]
    for link in links:
        if not link:
            continue
        try:  # try to download this photo
            photo = requests.get(link, timeout=30)
        except requests.exceptions.RequestException:
            failed += 1
            continue  # it failed, go to the next one
        if photo.status_code == 200:
            count += 1
            with open(f"data/images/img_{count:03d}.jpg", "wb") as f:
                f.write(photo.content)
print(count, "images saved,", failed, "failed")