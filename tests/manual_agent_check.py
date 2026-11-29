
"""Manual integration test using real Groq and Pinecone services."""

from src.agent.graph import build_agent

agent = build_agent()

question = (
    "Summarize the main financial performance and revenue "
    "of Microsoft in 2025."
)

result = agent.invoke({"query": question})

print("\nQUESTION:")
print(question)

print("\nINTENT:")
print(result.get("intent"))

print("\nRETRIEVED DOCUMENTS:")
print(len(result.get("retrieved_docs", [])))

print("\nANSWER:")
print(result.get("answer"))

print("\nCITATIONS:")
for citation in result.get("citations", []):
    print("-", citation)