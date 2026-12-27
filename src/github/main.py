from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.agents import create_agent
from dotenv import load_dotenv

load_dotenv()

def main():
    model = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite"
    )

    tools = []

    agent_executor = create_agent(model, tools)

    print("Welcome! I'm your AI assistant. Type 'quit' to exit.")
    print("You can ask me questions or chat with me.")

    while True:
        user_input = input("\nYou: ").strip()

        if user_input.lower() == "quit":
            break

        if not user_input:
            continue

        print("\nAssistant: ", end="", flush=True)

        for chunk in agent_executor.stream(
            {"messages": [HumanMessage(content=user_input)]},
            stream_mode="updates"
        ):
            if "model" in chunk:
                messages = chunk["model"]["messages"]

                for message in messages:
                    content = message.content

                    if isinstance(content, list):
                        for block in content:
                            if block.get("type") == "text":
                                print(block["text"], end="")
                    else:
                        print(content, end="")

        print()

if __name__ == "__main__":
    main()