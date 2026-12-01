import requests

url = "https://www.google.com/search"

response = requests.get(
    url,
    params={"q": "Python programming"},
    headers={
        "User-Agent": "Mozilla/5.0"
    },
    timeout=15
)

print("Status:", response.status_code)
print("Final URL:", response.url)
print("HTML length:", len(response.text))
print(response.text[:500])
