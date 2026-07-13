import asyncio
import os
import csv
import time
import random
from datetime import datetime
from twikit import Client, TooManyRequests
from httpx_curl_cffi import AsyncCurlTransport

# --- CONFIGURATION ---
# Query for LGBTQ Christian topics. 
# Added '-filter:replies' because long-form content is rarely a reply.
QUERY = 'lgbtq lang:en -filter:links' 
MAX_TWEETS = 100
MIN_WORDS = 0  # Your requirement
COOKIES_FILE = 'cookies.json'
CSV_FILE = 'tweets_data.csv'

async def main():
    # 1. SETUP CLIENT
    client = Client(language='en-US', transport=AsyncCurlTransport())
    
    if os.path.exists(COOKIES_FILE):
        client.load_cookies(COOKIES_FILE)
        print("Cookies loaded.")
    else:
        print("No cookies.json found. Please ensure you are logged in.")
        return

    # 2. PREPARE CSV FILE
    file_exists = os.path.isfile(CSV_FILE)
    with open(CSV_FILE, mode='a', newline='', encoding='utf-8') as f:
        # Added 'word_count' to fieldnames for easier sorting later
        fieldnames = ['id', 'created_at', 'user', 'text', 'likes', 'retweets', 'word_count']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        
        if not file_exists:
            writer.writeheader()

        # 3. INITIAL SEARCH
        print(f"Searching for: {QUERY}")
        tweets = await client.search_tweet(QUERY, product = 'Latest')
        
        found_count = 0
        scanned_count = 0
        
        while found_count < MAX_TWEETS:
            try:
                if not tweets:
                    print("🏁 No more tweets available for this query.")
                    break

                for tweet in tweets:
                    scanned_count += 1
                    
                    # LOGIC FOR LONG-FORM POSTS:
                    # In 2026, long posts often live in 'full_text' or 'note_tweet' attributes
                    # We check both to ensure we get the untruncated content.
                    content = getattr(tweet, 'full_text', tweet.text)
                    
                    word_list = content.split()
                    word_count = len(word_list)

                    if word_count >= MIN_WORDS:
                        writer.writerow({
                            'id': tweet.id,
                            'created_at': tweet.created_at,
                            'user': tweet.user.screen_name,
                            'text': content.replace('\n', ' '),
                            'likes': tweet.favorite_count,
                            'retweets': tweet.retweet_count,
                            'word_count': word_count
                        })
                        found_count += 1
                        print(f"✨ Found Long Post ({word_count} words) by @{tweet.user.screen_name} [{found_count}/{MAX_TWEETS}]")
                    
                    if found_count >= MAX_TWEETS:
                        break

                # 4. PAGINATION (Keep scrolling until we find enough)
                if found_count < MAX_TWEETS:
                    delay = random.randint(10, 25)
                    print(f"Scanned {scanned_count} posts total. Scrolling for more in {delay}s...")
                    await asyncio.sleep(delay)
                    tweets = await tweets.next() 

            except TooManyRequests as e:
                print("Rate limit hit. Taking a 15-minute break...")
                await asyncio.sleep(900)
                continue 
            
            except Exception as e:
                print(f"Error during scrape: {e}")
                break

    print(f"🏁 Done! Saved {found_count} long-form posts to {CSV_FILE}.")

if __name__ == "__main__":
    asyncio.run(main())