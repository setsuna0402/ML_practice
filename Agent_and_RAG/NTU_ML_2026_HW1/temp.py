from googlesearch import search

test_question = "請問誰是 Taylor Swift？"

urls = list(search(
    test_question,
    num_results=6,
    lang="zh",
    unique=True,
    advanced=True
))

print("URLs found:", len(urls))

for url in urls:
    print(url)


results = list(search(
    "Python programming",
    num_results=5,
    lang="en",
    sleep_interval=2
))

print("Results:", len(results))
print(results)
