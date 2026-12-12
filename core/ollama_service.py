import ollama


class OllamaService:
    def __init__(self, model: str):
        self.model = "llama3"  # local model

    def add_user_message(self, messages: list, message):
        messages.append({
            "role": "user",
            "content": message if isinstance(message, str) else message.content
        })

    def add_assistant_message(self, messages: list, message):
        messages.append({
            "role": "assistant",
            "content": message
        })

    def text_from_message(self, message):
        return message

    def chat(
        self,
        messages,
        system=None,
        temperature=1.0,
        stop_sequences=[],
        tools=None,
        thinking=False,
        thinking_budget=1024,
    ):
        response = ollama.chat(
            model=self.model,
            messages=messages
        )

        return response["message"]["content"]