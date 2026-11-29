from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from src.agent.prompts import PLANNER_SYSTEM_PROMPT, QueryPlan
from src.config import get_settings

settings = get_settings()

llm = ChatGroq(
    model=settings.groq_model,
    api_key=settings.groq_api_key,
    temperature=0,
)

planner = llm.with_structured_output(QueryPlan)

result = planner.invoke(
    [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(
            content="What was Microsoft's revenue in 2025?"
        ),
    ]
)

print("Groq connection successful!")
print("Detected intent:", result.intent)
print("Extracted targets:", result.targets)