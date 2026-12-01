import requests
from bs4 import BeautifulSoup

url = "https://html.duckduckgo.com/html/"

r = requests.get(
    url,
    params={"q": "Taylor Swift"},
    headers={
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/html"
    },
    timeout=15
)

print("Status:", r.status_code)
print("HTML length:", len(r.text))

soup = BeautifulSoup(r.text, "html.parser")
print("Result links:", len(soup.select(".result__a")))

soup = BeautifulSoup(r.text, "html.parser")

print("Title:", soup.title.get_text(strip=True) if soup.title else None)
print("Final URL:", r.url)
print("Body preview:")
print(soup.get_text(" ", strip=True)[:1500])
