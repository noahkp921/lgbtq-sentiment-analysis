import asyncio
import os
import csv
import time
import random
from datetime import datetime
from twikit import Client, TooManyRequests
from httpx_curl_cffi import AsyncCurlTransport

# --- CONFIGURATION ---
QUERY = 'Knicks lang:en' # "lang:en" ensures you only get English
MAX_TWEETS = 100
COOKIES_FILE = 'cookies.json'
CSV_FILE = 'tweets_data.csv'
MIN_COUNT = 10

async def main():
    # 1. SETUP CLIENT
    client = Client(language='en-US', transport=AsyncCurlTransport())
    
    if os.path.exists(COOKIES_FILE):
        client.load_cookies(COOKIES_FILE)
        print("Cookies loaded.")
    else:
        print("No cookies.json found. Please create it manually as discussed.")
        return

    # 2. PREPARE CSV FILE
    file_exists = os.path.isfile(CSV_FILE)
    with open(CSV_FILE, mode='a', newline='', encoding='utf-8') as f:
        fieldnames = ['id', 'created_at', 'user', 'text', 'likes', 'retweets']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        
        if not file_exists:
            writer.writeheader() # Only write header if it's a new file

        # 3. INITIAL SEARCH
        print(f"Starting scrape for: {QUERY}")
        tweets = await client.search_tweet(QUERY, product='Latest')
        
        count = 0
        while count < MAX_TWEETS:
            try:
                if not tweets:
                    print("No more tweets found.")
                    break

                for tweet in tweets:
                    # Save to CSV
                    words = tweet.text.split()
                    word_count = len(words)

                    #if word_count >= MIN_COUNT:
                    writer.writerow({
                    'id': tweet.id,
                    #'word_count': word_count,
                    'created_at': tweet.created_at,
                    'user': tweet.user.screen_name,
                    'text': tweet.text.replace('\n', ' '), # Clean newlines for CSV
                    'likes': tweet.favorite_count,
                    'retweets': tweet. retweet_count
                    })
                    #else:
                        #continue
                    
                    count += 1
                    if count % 10 == 0:
                        print(f"Collected {count}/{MAX_TWEETS} tweets...")
                    
                    if count >= MAX_TWEETS:
                        break

                # 4. PAGINATION (Get older tweets)
                if count < MAX_TWEETS:
                    delay = random.randint(5, 10)
                    print(f"Scrolling to older tweets in {delay}s...")
                    await asyncio.sleep(delay)
                    
                    # This fetches the "next page" of older results
                    tweets = await tweets.next() 

            except TooManyRequests as e:
                wait_time = int(getattr(e, 'rate_limit_reset', time.time() + 900)) - int(time.time())
                print(f"Rate limit hit. Sleeping for {wait_time} seconds...")
                await asyncio.sleep(max(wait_time, 60))
                # After sleeping, try to get the same page again
                continue 
            
            except Exception as e:
                print(f"Error: {e}")
                break

    print(f"Done! {count} tweets saved to {CSV_FILE}.")

if __name__ == "__main__":
    asyncio.run(main())