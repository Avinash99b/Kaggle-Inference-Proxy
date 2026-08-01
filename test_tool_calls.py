import sys
from openai import OpenAI

def test_model_tool_support(base_url: str = "https://hidden-for-privacy"):
    # 1. Initialize client pointed at your local endpoint
    client = OpenAI(
        base_url=base_url,
        api_key="hidden-for-privacy"  # Dummy key required by the SDK
    )
    
    # 2. Fetch the active model name from the endpoint
    try:
        models = client.models.list()
        model_name = models.data[0].id
        print(f"Testing model: '{model_name}' on {base_url}")
    except Exception as e:
        print(f"Failed to connect to local server: {e}")
        sys.exit(1)

    # 3. Define a simple mathematical test tool schema
    test_tools = [
        {
            "type": "function",
            "function": {
                "name": "calculate_square",
                "description": "Calculates the square of a given integer number.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "number": {"type": "integer", "description": "The number to square"}
                    },
                    "required": ["number"]
                }
            }
        }
    ]

    # 4. Craft a prompt that forces tool usage
    messages = [{"role": "user", "content": "Run the calculate_square function for the number 12."}]

    # 5. Execute the payload request
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=test_tools,
            tool_choice="auto",
            temperature=0.0  # Zero out randomness for deterministic detection
        )
        
        response_message = response.choices[0].message
        tool_calls = response_message.tool_calls

        # 6. Evaluate and display capability results
        if tool_calls:
            print("\n[SUCCESS] The model natively supports tool calling!")
            for call in tool_calls:
                print(f" -> Function Named: '{call.function.name}'")
                print(f" -> JSON Arguments: {call.function.arguments}")
        else:
            print("\n[FAILED] The model does NOT support tool calling.")
            print(" -> Reason: Model responded with raw conversational text instead of a tool call.")
            print(f" -> Raw Output: {response_message.content}")
            
    except Exception as e:
        print("\n[FAILED] Endpoint threw an error during tool calling execution.")
        print(f" -> Error Message: {e}")

if __name__ == "__main__":
    test_model_tool_support()
