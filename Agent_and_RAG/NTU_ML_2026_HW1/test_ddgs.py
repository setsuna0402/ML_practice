from ddgs import DDGS

results = DDGS().text("請問誰是 Taylor Swift？", max_results=3)

for r in results:
    print("Title:", r["title"])
    print("URL:", r["href"])
    print("Snippet:", r["body"])
    print()
