# -*- coding: utf-8 -*-
"""ML2025 Homework 1 - Retrieval Augmented Generation with Agents.

Adapted minimally from the supplied course example:
  - LLaMA 3.1 8B -> Qwen3-8B-Q8_0.gguf via Llama.from_pretrained()
  - Replace DDGS / manual HTML scraping with Firecrawl Search + Markdown.
  - Preserve Agent TODOs, RAG pipeline, and submission logic.

Colab/Kaggle setup (run in a separate notebook cell before running this script):

    %pip install -U huggingface-hub
    %pip install -U firecrawl-py

Install a recent CUDA-enabled llama-cpp-python build appropriate for your CUDA/runtime.
The original course's llama-cpp-python==0.3.4 is too old for reliable Qwen3 use.

Set FIRECRAWL_API_KEY in your environment before running.

Run in a notebook with:
    %run ml2025_hw1_qwen3_extraction_rag_firecrawl.py

Or with Python (Python 3.10+ recommended):
    python ml2025_hw1_qwen3_extraction_rag_firecrawl.py

Outputs require setting STUDENT_ID and deliberately calling answer_all_questions().
"""

# ============================================================
# Environment Setup / Download dataset
# ============================================================
from pathlib import Path
from urllib.request import urlretrieve


OUTPUT_DIR = Path("./result_keyword_question_rag")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
'''
def download_if_missing(filename: str, url: str) -> None:
    if not Path(filename).exists():
        print(f"Downloading {filename} ...")
        urlretrieve(url, filename)


download_if_missing("public.txt", "https://www.csie.ntu.edu.tw/~ulin/public.txt")
download_if_missing("private.txt", "https://www.csie.ntu.edu.tw/~ulin/private.txt")
'''
# In Google Colab, mount Drive separately if you want to save outputs there:
# from google.colab import drive
# drive.mount('/content/drive')
# %cd /content/drive/MyDrive/your-folder   # Notebook cell only

# Optional CUDA runtime check (Colab / Kaggle):
# import torch
# if not torch.cuda.is_available():
#     raise RuntimeError("GPU runtime unavailable; inference may be very slow.")

# ============================================================
# Prepare the LLM and LLM utility function
# ============================================================
from llama_cpp import Llama

llm = Llama.from_pretrained(
    repo_id="Qwen/Qwen3-8B-GGUF",
    filename="Qwen3-8B-Q8_0.gguf",
    n_gpu_layers=-1,
    n_ctx=16384,
    verbose=False,
)


def generate_response(_model: Llama, _messages: list) -> str:
    """Infer with the given chat messages (Qwen3 non-thinking baseline)."""
    # Do not mutate the caller's messages.
    messages = [msg.copy() for msg in _messages]
    # Qwen3 soft switch: avoid spending the 512-token budget on thinking.
    for msg in reversed(messages):
        if msg.get("role") == "user":
            msg["content"] = str(msg["content"]) + "\n/no_think"
            break

    output = _model.create_chat_completion(
        messages=messages,
        max_tokens=512,       # TODO (optional experiment): vary generation length.
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        repeat_penalty=1.0,
        # No LLaMA-specific stop tokens: let the GGUF chat template handle it.
    )["choices"][0]["message"]["content"] or ""

    # Defensive handling for Qwen3 thinking tags, if any leak through.
    if "</think>" in output:
        output = output.split("</think>", 1)[-1]
    return output.strip()


# ============================================================
# Search Tool (Firecrawl; original interface retained)
# ============================================================
import os
import asyncio
from typing import List
from firecrawl import Firecrawl


async def search(keyword: str, n_results: int = 3) -> List[str]:
    """Search the web with Firecrawl and return page Markdown as List[str].

    Firecrawl searches and scrapes pages in one API call, replacing DDGS,
    get_htmls(), BeautifulSoup, and the original UTF-8 HTML filter.
    """
    api_key = os.environ.get("FIRECRAWL_API_KEY")
    if not api_key:
        raise RuntimeError(
            "FIRECRAWL_API_KEY is missing. "
            "Set it in your terminal before running the script."
        )

    def run_search():
        client = Firecrawl(api_key=api_key)
        return client.search(
            query=keyword,
            limit=n_results,
            scrape_options={"formats": ["markdown"]},
        )

    try:
        # The Firecrawl SDK search method is synchronous.
        response = await asyncio.to_thread(run_search)
    except Exception as e:
        print(f"Firecrawl search failed: {type(e).__name__}: {e}", flush=True)
        return []

    # Current Firecrawl SDK uses an object with `.web` and page `.markdown`.
    pages = response.get("web", []) if isinstance(response, dict) else (response.web or [])
    documents = []
    for page in pages:
        if isinstance(page, dict):
            markdown = page.get("markdown")
        else:
            markdown = getattr(page, "markdown", None)
        if isinstance(markdown, str) and markdown.strip():
            documents.append(markdown.strip())

    print(f"Firecrawl retrieved {len(documents)} documents", flush=True)
    return documents[:n_results]

# ============================================================
# Test the LLM inference pipeline (run manually if desired)
# ============================================================
test_question = "請問誰是 Taylor Swift？"
messages = [
    {
        "role": "system",
        "content": "你是 Qwen3-8B，是用來回答問題的 AI。使用中文時只會使用繁體中文來回答問題。",
    },
    {"role": "user", "content": test_question},
]
# print(generate_response(llm, messages))
'''
results = asyncio.run(search(test_question)) 
print(type(results))    # <class 'list'>
print(len(results))     # 成功取得幾個網頁

print(results[0])       # 第一個網頁全部文字
# print(results[1])       # 第二個網頁全部文字
'''
# ============================================================
# Agents
# ============================================================
class LLMAgent:
    def __init__(
        self,
        role_description: str,
        task_description: str,
        llm: str = "Qwen3-8B",
    ):
        self.role_description = role_description
        self.task_description = task_description
        self.llm = llm

    def inference(self, message: str) -> str:
        if self.llm == "Qwen3-8B":
            # TODO: Design the system prompt and user prompt here.
            # Format the messages first.
            messages = [
                {"role": "system", "content": f"{self.role_description}"},
                {"role": "user", "content": f"{self.task_description}\n{message}"},
            ]
            return generate_response(llm, messages)
        else:
            # TODO: If you want to use LLMs other than the given one,
            # please implement the inference part on your own.
            return ""


# ============================================================
# TODO: Design role and task descriptions for each agent.
# ============================================================
# This agent may help you filter out irrelevant parts in question descriptions.
question_extraction_agent = LLMAgent(
    role_description="你是一名問題分析師. 擅長從文章中提取真正問題.",
    task_description="閱讀以下對話, 其當中包括不同訊息. 你需要理解當中真正問題並告訴我真正的問題是什麽. 按照以下格式: 問題:",
)

# This agent may help you extract search keywords for more accurate results.
keyword_extraction_agent = LLMAgent(
    role_description="你是一名搜尋資料專家. 擅長從問題中提取合適問搜索引擎的關鍵詞.",
    task_description="閱讀以下問題, 理解真正問題並為其提取合適的關鍵詞. 一至四個繁體中文或英文的關鍵詞. 回答只包括關鍵字",
)

# Core QA component.
qa_agent = LLMAgent(
    role_description="你是 Qwen3-8B，是用來回答問題的 AI。使用中文時只會使用繁體中文來回答問題。",
    task_description="請回答以下問題：",
)


# ============================================================
# RAG pipeline
# TODO: Implement your pipeline.
# Suggested stages from class: naive -> naive RAG -> RAG with agents.
# ============================================================
async def pipeline(question: str) -> str:
    # TODO: Implement your pipeline.
    # Currently, it only feeds the question directly to the LLM.
    # You may want to get the final results through multiple inferences.
    # Reminder: keep input + output within n_ctx=4096 tokens.
    
    question_prompt = "閱讀此對話, 告訴我真正的問題(如對話中有相關的背景資訊, 請保留). 嚴禁提及對話本身没有提供的資訊或答案. 如對話簡短(少於20字), 可以保留原始對話不變: {}".format(question)
    real_question = question_extraction_agent.inference(question_prompt)
    print(real_question) 
    extraction_prompt = "為此問題提供適合的搜尋用關鍵字: {}".format(real_question)
    key_words = keyword_extraction_agent.inference(extraction_prompt)
    print(key_words) 
    
    documents = await search(key_words, n_results=3)

    if not documents:
        return "搜尋失敗,沒有取得參考資料."

    context = "\n\n".join(
        f"[Document {i+1}]\n{doc[:3500]}"
        for i, doc in enumerate(documents)
    )

    prompt = "請根據以下參考資料回答問題.只使用參考資料中的資訊.如果參考資料不足,請明確說明\
              參考資料：{}\
              問題：{}\
              請使用繁體中文回答.".format(context, real_question)
    return qa_agent.inference(prompt)


# ============================================================
# Answer the questions using your pipeline!
# Preserves homework indexing and output-file format.
# ============================================================
STUDENT_ID = "R03222072"  # TODO: Fill in your student ID first.


async def answer_all_questions():
    student_id = STUDENT_ID.lower()
    if not student_id:
        raise ValueError("Set STUDENT_ID before generating submission files.")

    with open("./public.txt", "r", encoding="utf-8") as input_f:
        questions = input_f.readlines()
        questions = [line.strip().split(",")[0] for line in questions]
        for index, question in enumerate(questions, 1):
            output_path = OUTPUT_DIR / f"{student_id}_{index}.txt"
            if output_path.exists():
                continue
            answer = await pipeline(question)
            answer = answer.replace("\n", " ")
            print(index, answer)
            with output_path.open("w", encoding="utf-8") as output_f:
                print(answer, file=output_f)
    '''
    with open("./private.txt", "r", encoding="utf-8") as input_f:
        questions = input_f.readlines()
        for index, question in enumerate(questions, 31):
            output_path = OUTPUT_DIR / f"{student_id}_{index}.txt"
            if output_path.exists():
                continue
            answer = await pipeline(question)
            answer = answer.replace("\n", " ")
            print(index, answer)
            with output_path.open("a", encoding="utf-8") as output_f:
                print(answer, file=output_f)
    '''
    # Combine the results into one file, same as the original homework.
    with open(OUTPUT_DIR / f"{student_id}.txt", "w", encoding="utf-8") as output_f:
        for index in range(1, 91):
            with open(OUTPUT_DIR / f"{student_id}_{index}.txt", "r", encoding="utf-8") as input_f:
                answer = input_f.readline().strip()
                print(answer, file=output_f)


if __name__ == "__main__":
    print("Qwen3-8B loaded. Test with: print(generate_response(llm, messages))")
    print("For a single question: asyncio.run(pipeline('你的問題'))")
    print("Set STUDENT_ID, then run asyncio.run(answer_all_questions()) when ready.")
    
    # results = asyncio.run(pipeline(test_question))
    # print(results)
    # print("ABC")
    asyncio.run(answer_all_questions())
    llm.close()
    del llm
