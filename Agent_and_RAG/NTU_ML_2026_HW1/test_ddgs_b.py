from ddgs import DDGS

query = "Taylor Swift biography"

for backend in ["bing", "duckduckgo", "google"]:
    try:
        results = DDGS(timeout=15).text(
            query,
            max_results=3,
            backend=backend
        )
        print(f"\n{backend}: {len(results)} results")

        for r in results:
            print(r["title"], r["href"])

    except Exception as e:
        print(f"{backend}: {type(e).__name__}: {e}")
