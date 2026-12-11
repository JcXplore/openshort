"""One-time YouTube sign-in for yt_performance: prints the .env lines to paste.

Run on your own computer (it opens a browser), not in Docker:

    pip install google-auth-oauthlib
    python tools/yt_auth.py path/to/client_secret.json

The JSON is the "Desktop app" OAuth client downloaded from Google Cloud
Console (APIs & Services > Credentials), in a project with the YouTube Data
API v3 and the YouTube Analytics API enabled. Read-only scopes: it can see
your channel's videos and analytics, never change them.
"""
import json
import sys

from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = [
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]

if len(sys.argv) != 2:
    sys.exit(__doc__)

flow = InstalledAppFlow.from_client_secrets_file(sys.argv[1], SCOPES)
# prompt=consent makes Google return a refresh token even on a second run.
creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
client = json.load(open(sys.argv[1]))["installed"]
print("\nAdd these to your .env, then restart the backend:\n")
print(f"YT_CLIENT_ID={client['client_id']}")
print(f"YT_CLIENT_SECRET={client['client_secret']}")
print(f"YT_REFRESH_TOKEN={creds.refresh_token}")
