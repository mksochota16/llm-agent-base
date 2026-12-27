import os

from dotenv import load_dotenv

from llm_agent_base import AgentBase, LLMConnectionConfig

load_dotenv()

config = LLMConnectionConfig(
    model=os.environ["MODEL"],
    base_url=os.environ["BASE_URL"],
    api_key=os.environ["OPENROUTER_API_KEY"],
)

agent = AgentBase(
    system_prompt="You are a helpful assistant. Keep your answers concise.",
    llm_config=config,
)

print("Chat session started. Type 'quit' to exit, 'reset' to start a new conversation.\n")

while True:
    user_input = input("You: ").strip()
    if not user_input:
        continue
    if user_input.lower() == "quit":
        break
    if user_input.lower() == "reset":
        agent.reset_conversation()
        print("Conversation reset.\n")
        continue

    response = agent.chat(user_input)
    print(f"Agent: {response}\n")
