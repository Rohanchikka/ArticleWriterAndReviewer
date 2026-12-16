<article>
    # Function Calling in AI Agents
### Connecting Language Reasoning to Deterministic Action Execution

When we were building our first enterprise automation agent at Scaler, we ran straight into a wall. The LLM could draft brilliant responses explaining how to resolve a billing dispute, but it could not access the database to issue the refund. Every time a customer asked for an account update, the model hallucinated plausible data instead of pulling real records. We realized quickly that language models are incredible reasoners, but without a hands-on execution bridge to real systems, they remain stuck in a text-only vacuum.

In this lesson, we will cover:
- The architectural transition from passive text generation to active execution.
- The step-by-step mechanics of tool schemas and agent invocation loops.
- Hands-on Python implementations of function-calling workflows.
- Advanced patterns for schema optimization, error handling, call chaining, timeouts, rate limiting, and security.
- How function calling grounds agent reasoning in frameworks like ReAct.

## Section 1: Introduction

A standalone model encounters three main obstacles when deployed in enterprise software architectures:
1. **The Knowledge Wall:** Training data cutoffs prevent access to real-time facts or private internal databases.
2. **The Execution Wall:** Text generation alone cannot update a database, send an email, or dispatch an API request.
3. **The Ability Wall:** Complex mathematical calculations or specialized cryptographic operations are prone to hallucination when processed purely through language tokens.

Function calling enables software applications to grant external capabilities to an LLM. Instead of producing free-form text, the model evaluates user prompts against declared tool signatures. If an external tool is required, the model outputs a structured request containing the tool name and exact arguments.

```
Unstructured Prompt  -->  LLM Reasoning  -->  Structured Tool Call  -->  Application Execution  -->  LLM Final Answer
```

This structural shift transforms passive Q&A assistants into active system operators. Common enterprise applications include fetching live stock prices, executing SQL queries against analytical datastores, updating CRM records, and triggering deployment pipelines [[1]](https://docs.aws.amazon.com/prescriptive-guidance/latest/agentic-ai-patterns/tool-based-agents-for-calling-functions.html), [[2]](https://www.promptingguide.ai/agents/function-calling), [[3]](https://flatt.tech/research/posts/securing-llm-function-calling/).

## Section 2: How Function Calling Works

Function calling operates through an orchestration loop between your client code and the model provider. The model itself never executes external functions directly. Instead, your application registers tool schemas, inspects model requests, executes local functions, and returns observations back to the LLM context.

Every tool is exposed to the model via a formal schema definition, typically formatted in JSON Schema. A standard definition contains three main fields:
- `name`: A unique machine-readable identifier for the function (e.g., `get_weather`).
- `description`: Detailed natural-language guidance explaining when and how the tool should be used.
- `parameters`: A JSON Schema object defining required input keys, data types, and value constraints.

```mermaid
sequenceDiagram
    actor User as User
    participant App as Developer App
    participant LLM as LLM (Model)

    User->>App: "What's the weather in Paris?"
    App->>LLM: Tool Definitions + Prompt Messages
    LLM-->>App: Return Tool Call: get_weather(location="paris")
    App->>App: Execute local code: get_weather("paris")
    App->>LLM: Send Prior Messages + Tool Results (14°C)
    LLM-->>App: Final Response: "It's currently 14°C in Paris."
    App-->>User: "It's currently 14°C in Paris."
```
Image 1: End-to-End Multi-Step Function Calling Sequence Diagram

When a user query arrives, the application packages the available tool definitions along with the conversation history and sends them to the API. The model evaluates whether the user request requires an external call. If required, it generates a structured response containing a `tool_calls` payload. The application intercepts this payload, executes the corresponding Python function, and returns the output inside a message with the `tool` role [[2]](https://www.promptingguide.ai/agents/function-calling), [[4]](https://platform.openai.com/docs/guides/function-calling), [[5]](https://apxml.com/courses/building-advanced-llm-agent-tools/chapter-1-llm-agent-tooling-foundations/tool-input-output-schemas).

## Section 3: Implementing Function Calling

Below, you will walk through building end-to-end function calling loops in Python using both the OpenAI and Gemini APIs. You will define custom function schemas, prompt the models, parse their structured responses, execute local code, and feed the final results back to complete the interaction turns.

### Implementing Function Calling with OpenAI

1. First, we import the required dependencies and define a local Python function to retrieve weather metrics.

```python
import json
import os
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def get_weather(location: str, unit: str = "celsius") -> str:
    """Mock implementation of a live weather API lookup."""
    return json.dumps({
        "location": location,
        "temperature": "14",
        "unit": unit,
        "condition": "Cloudy"
    })
```

2. Next, we construct the declarative JSON Schema representing the tool definition.

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetch the current weather forecast for a given geographic location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g., Paris, France"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature measurement scale."
                    }
                },
                "required": ["location"],
                "additionalProperties": False
            },
            "strict": True
        }
    }
]
```

3. We initiate the conversation by passing our user prompt and tool definitions to the OpenAI model.

```python
messages = [
    {"role": "user", "content": "What is the weather like in Paris right now?"}
]

response = client.chat.completions.create(
    model="gpt-4o",
    messages=messages,
    tools=tools,
    tool_choice="auto"
)

response_message = response.choices[0].message
messages.append(response_message)
```

4. We inspect the assistant's response to check if a tool call was emitted, extract the arguments, and execute our local Python function.

```python
tool_calls = response_message.tool_calls

if tool_calls:
    for tool_call in tool_calls:
        function_name = tool_call.function.name
        function_args = json.loads(tool_call.function.arguments)
        
        if function_name == "get_weather":
            tool_output = get_weather(
                location=function_args.get("location"),
                unit=function_args.get("unit", "celsius")
            )
            
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_output
            })
```

5. Finally, we send the updated context back to the model to produce a user-facing natural language response.

```python
final_response = client.chat.completions.create(
    model="gpt-4o",
    messages=messages
)

print(final_response.choices[0].message.content)
```

It outputs:
```text
The weather in Paris is currently cloudy with a temperature of 14°C.
```

### Implementing Function Calling with Gemini API

1. We configure the Gemini client and declare the tool interface schema using Google GenAI types.

```python
from google import genai
from google.genai import types

gemini_client = genai.Client()

weather_function_declaration = {
    "name": "get_weather",
    "description": "Fetch the current weather forecast for a given geographic location.",
    "parameters": {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "The city and state, e.g., Paris, France"
            },
            "unit": {
                "type": "string",
                "enum": ["celsius", "fahrenheit"],
                "description": "Temperature measurement scale."
            }
        },
        "required": ["location"]
    }
}

gemini_tools = types.Tool(function_declarations=[weather_function_declaration])
gemini_config = types.GenerateContentConfig(tools=[gemini_tools])
```

2. We prompt Gemini and evaluate whether the response requests a function call.

```python
user_prompt = "What is the weather like in Paris right now?"

contents = [
    types.Content(role="user", parts=[types.Part(text=user_prompt)])
]

gemini_response = gemini_client.models.generate_content(
    model="gemini-2.5-flash",
    contents=contents,
    config=gemini_config
)

candidate_part = gemini_response.candidates[0].content.parts[0]

if candidate_part.function_call:
    call = candidate_part.function_call
    print(f"Requested Tool: {call.name}")
    print(f"Arguments: {call.args}")
```

It outputs:
```text
Requested Tool: get_weather
Arguments: {'location': 'Paris'}
```

3. We execute the local function and return the structured observation back to Gemini using a matching call ID.

```python
if candidate_part.function_call:
    call = candidate_part.function_call
    tool_result = get_weather(location=call.args.get("location", "Paris"))
    
    contents.append(gemini_response.candidates[0].content)
    
    function_response_part = types.Part.from_function_response(
        name=call.name,
        response={"result": json.loads(tool_result)},
        id=call.id
    )
    
    contents.append(types.Content(role="user", parts=[function_response_part]))
    
    final_gemini_response = gemini_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
        config=gemini_config
    )
    
    print(final_gemini_response.text)
```

It outputs:
```text
The weather in Paris is currently cloudy with a temperature of 14°C.
```

These multi-turn exchanges demonstrate how function calling bridges language model reasoning with local code execution across major model providers [[4]](https://platform.openai.com/docs/guides/function-calling), [[6]](https://ai.google.dev/gemini-api/docs/function-calling), [[7]](https://platform.openai.com/docs/api-reference/chat/create).

## Section 4: Advanced Patterns

Production implementations of function calling require handling network volatility, chaining interdependent actions, optimizing schemas, managing operational constraints, and enforcing strict security boundaries.

### Failure Recovery and Structured Error Handling

Tools can encounter network errors, invalid arguments, or third-party service downtime. For transient failures like network glitches, implement exponential backoff retries within your tool execution layer. When a tool call fails due to invalid parameters or missing data, do not let your execution loop throw unhandled runtime crashes. Instead, capture the error and return a structured message to the model [[8]](https://www.vellum.ai/blog/what-to-do-when-an-llm-request-fails).

```json
{
  "success": false,
  "error": {
    "type": "InputValidationError",
    "message": "Invalid user_id: 'abc'. Parameter must be a positive integer.",
    "suggestion": "Prompt the user to provide a valid numeric user ID."
  }
}
```

Returning structured errors enables the LLM to inspect the failure, adjust its reasoning, and attempt a self-correction step in the next turn [[8]](https://www.vellum.ai/blog/what-to-do-when-an-llm-request-fails), [[9]](https://apxml.com/courses/building-advanced-llm-agent-tools/chapter-1-llm-agent-tooling-foundations/tool-error-handling), [[10]](https://apxml.com/courses/prompt-engineering-agentic-workflows/chapter-2-advanced-prompting-agent-control/prompting-self-correction-error-handling).

### Chaining Multiple Function Calls for Complex Tasks

Complex user queries often require multi-step tool interactions where the output of one tool feeds directly into the parameters of the next. For instance, answering "Get the current weather for my current location" requires a two-step sequence:
1. Call `get_current_location()` to resolve coordinates or city names.
2. Receive the location observation, then call `get_weather(location=resolved_location)`.

Models supporting compositional or sequential tool invocation handle this natively inside the loop. The agent shell executes the first function, returns the observation to the context window, and lets the LLM emit the second tool call before finalizing the natural language output [[6]](https://ai.google.dev/gemini-api/docs/function-calling).

### Schema Optimization for Precise Tool Selection

Model reasoning relies heavily on the quality of parameter schemas. Follow these core schema design guidelines:
- **Use explicit parameter types:** Prefer `integer` or `boolean` over generic `string` types.
- **Enforce constrained enums:** If an argument accepts a fixed set of options (e.g., status flags or units), define explicit schema enums to prevent hallucinated values.
- **Limit active tool counts:** Providing more than 20 to 30 active tools simultaneously increases tool confusion and lowers routing precision. Use dynamic tool selection or sub-agent delegation when managing large toolsets [[5]](https://apxml.com/courses/building-advanced-llm-agent-tools/chapter-1-llm-agent-tooling-foundations/tool-input-output-schemas), [[11]](https://productschool.com/blog/artificial-intelligence/ai-agents-product-managers).

### Real-World Operational Considerations: Timeouts and Rate Limits

In production environments, tools interacting with external microservices or third-party APIs can hang or exceed rate limits:
- **Timeouts:** Every external call inside a tool execution runner must have a strict timeout threshold (e.g., 5 seconds). If a tool execution times out, report the event back to the model as a structured `TimeoutError` so the agent loop does not freeze indefinitely.
- **Rate Limiting:** Protect your external backend APIs by enforcing application-level rate limits on agent tool calls. If a tool exceeds provider quotas, implement randomized backoff delays or gracefully inform the model to fall back to alternative data sources [[8]](https://www.vellum.ai/blog/what-to-do-when-an-llm-request-fails), [[9]](https://apxml.com/courses/building-advanced-llm-agent-tools/chapter-1-llm-agent-tooling-foundations/tool-error-handling).

### Security Best Practices and Threat Mitigations

Connecting models to system tools expands your application's attack surface. The primary vulnerabilities in tool execution layers are:

1. **Server-Side Request Forgery (SSRF):** If an agent executes URL retrieval tools, an attacker can use prompt injection to trick the model into querying internal IP addresses or private cloud metadata services. Countermeasures include routing external tool requests through forward proxies and validating IP address resolutions.
2. **Excessive Delegation:** Granting unrestricted API keys to tools allows malicious inputs to trigger unauthorized data modifications. Always enforce the Principle of Least Privilege by scoping credentials to fine-grained read/write limits.
3. **Command Injection:** Avoid running model-generated parameter strings inside system shell commands (`shell=True`). Validate all incoming function inputs against strict application-level validation logic before execution [[3]](https://flatt.tech/research/posts/securing-llm-function-calling/), [[12]](https://www.sourcery.ai/security/categories/insecure_tool_calls).

<aside>
💡 Always validate model-generated function arguments on your application backend. Treat all model tool calls as untrusted inputs from external clients.
</aside>

## Section 5: Conclusion

Function calling serves as the operational execution engine inside autonomous architectures like the ReAct (Reasoning and Acting) framework. ReAct structures model execution into an alternating pattern of reasoning and action:

```
Thought  -->  Action (Function Call)  -->  Observation (Tool Result)  -->  Updated Thought
```

By connecting language understanding to deterministic external execution, function calling transforms passive statistical models into capable AI systems. In upcoming lessons, we will build upon this foundation by combining function calling with multi-tool planning, agent memory architectures, and RAG systems [[1]](https://docs.aws.amazon.com/prescriptive-guidance/latest/agentic-ai-patterns/tool-based-agents-for-calling-functions.html), [[13]](https://www.ibm.com/think/topics/react-agent).

## References

1. Google. (n.d.). Function calling with the Gemini API. Google AI for Developers. https://ai.google.dev/gemini-api/docs/function-calling

2. OpenAI. (n.d.). Function calling with OpenAI's API. OpenAI Platform Documentation. https://platform.openai.com/docs/guides/function-calling

3. YouTube. (2024). Tool Calling Agent From Scratch. YouTube. https://www.youtube.com/watch?v=h8gMhXYAv1k

4. OpenAI. (n.d.). GPT-5 Prompting Guide. OpenAI Cookbook. https://github.com/openai/openai-cookbook/blob/main/examples/gpt-5/gpt-5_prompting_guide.ipynb

5. AWS Prescriptive Guidance. (n.d.). Tool-based agents for calling functions. AWS. https://docs.aws.amazon.com/prescriptive-guidance/latest/agentic-ai-patterns/tool-based-agents-for-calling-functions.html

6. Prompt Engineering Guide. (n.d.). Function Calling. Prompting Guide. https://www.promptingguide.ai/agents/function-calling

7. Yamakawa. (n.d.). Securing LLM Function-Calling: Risks & Mitigations for AI Agents. GMO Flatt Security. https://flatt.tech/research/posts/securing-llm-function-calling/

8. ApX Machine Learning. (n.d.). Best Practices for Tool Input and Output Schemas. ApX Machine Learning. https://apxml.com/courses/building-advanced-llm-agent-tools/chapter-1-llm-agent-tooling-foundations/tool-input-output-schemas

9. OpenAI. (n.d.). Chat Completions API Reference. OpenAI Platform Documentation. https://platform.openai.com/docs/api-reference/chat/create

10. Vellum AI. (n.d.). What to Do When an LLM Request Fails. Vellum AI Blog. https://www.vellum.ai/blog/what-to-do-when-an-llm-request-fails

11. ApX Machine Learning. (n.d.). Tool Error Handling. ApX Machine Learning. https://apxml.com/courses/building-advanced-llm-agent-tools/chapter-1-llm-agent-tooling-foundations/tool-error-handling

12. ApX Machine Learning. (n.d.). Prompting for Self-Correction and Error Handling. ApX Machine Learning. https://apxml.com/courses/prompt-engineering-agentic-workflows/chapter-2-advanced-prompting-agent-control/prompting-self-correction-error-handling

13. Product School. (n.d.). AI Agents for Product Managers. Product School. https://productschool.com/blog/artificial-intelligence/ai-agents-product-managers

14. Sourcery Security. (n.d.). Insecure Tool Calls. Sourcery Security. https://www.sourcery.ai/security/categories/insecure_tool_calls

15. IBM. (n.d.). What is a ReAct Agent? IBM. https://www.ibm.com/think/topics/react-agent
</article>