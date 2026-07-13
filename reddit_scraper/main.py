import requests
import pandas as pd
from datetime import datetime
import time

# 1. Config
query = "lgbtq christian"
start_date = "2021-01-21"
end_date = "2026-01-31"

# Convert dates to Unix timestamps for Reddit's search syntax
start_ts = int(datetime.strptime(start_date, "%Y-%m-%d").timestamp())
end_ts = int(datetime.strptime(end_date, "%Y-%m-%d").timestamp())

# Reddit search syntax for dates: 'timestamp:START..END'
# restrict_sr=0 searches ALL of reddit
search_url = f"https://www.reddit.com/search.json?q={query} timestamp:{start_ts}..{end_ts}&syntax=cloudsearch&sort=new&limit=100"

# 2. Crucial: Mimic a real browser
headers = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8'
}

print(f"Searching Reddit directly for '{query}'...")

try:
    response = requests.get(search_url, headers=headers, timeout=15)
    
    if response.status_code == 200:
        data = response.json().get('data', {}).get('children', [])
        posts = []
        
        for post in data:
            item = post['data']
            body = item.get('selftext', '').replace('\n', ' ')
            
            posts.append({
                "Date": datetime.fromtimestamp(item.get('created_utc')).strftime('%Y-%m-%d'),
                "Title": item.get('title'),
                "Body_Text": body,
                "Body_Word_Count": len(body.split()),
                "Subreddit": item.get('subreddit'),
                "Score": item.get('score'),
                "URL": f"https://reddit.com{item.get('permalink')}"
            })
        
        # 3. Save
        if posts:
            df = pd.DataFrame(posts)
            df.to_csv("reddit_direct_results.csv", index=False)
            print(f"✅ Success! Saved {len(df)} posts to 'reddit_direct_results.csv'")
        else:
            print("⚠️ No posts found for that specific query and date range.")
            
    elif response.status_code == 429:
        print("❌ Error 429: Reddit is rate-limiting your IP. Try again in a few minutes or use a VPN.")
    else:
        print(f"❌ Failed. Reddit returned status code: {response.status_code}")

except Exception as e:
    print(f"An unexpected error occurred: {e}")