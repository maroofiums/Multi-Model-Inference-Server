class MockRuntime:

    async def generate(
        self,
        model_id: str,
        messages: list[dict],
        temperature: float = 0.7
    ) -> str:

        user_message = next(
            (
                message["content"]
                for message in reversed(messages)
                if message["role"] == "user"
            ),
            "",
        )


        return (
            f"[Mock Model: {model_id}]"
            f"You asked: {user_message}"
        )