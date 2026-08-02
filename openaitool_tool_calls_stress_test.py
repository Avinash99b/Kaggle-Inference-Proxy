#!/usr/bin/env python3
"""
OpenAI-Compatible Endpoint Tool Call Stress Tester
Tests tool calling capabilities with large auto-generated prompts
Designed to stress test with ~32k context window in mind
"""

import os
import json
import sys
from typing import Optional
import random
import string
from datetime import datetime
from enum import Enum

try:
    from openai import OpenAI, APIError, APIConnectionError, RateLimitError
except ImportError:
    print("❌ openai package not found. Install with: pip install openai")
    sys.exit(1)


class TestResult(Enum):
    """Test result status"""
    PASS = "✓"
    FAIL = "✗"
    PARTIAL = "~"


class OpenAIToolCallTester:
    """Comprehensive stress tester for OpenAI-compatible endpoints with tool calling"""

    def __init__(
        self,
        api_endpoint: str,
        api_key: str,
        model: str = "gpt-4",
        max_tokens: int = 2000,
        context_size: int = 32000,
    ):
        """
        Initialize tester
        
        Args:
            api_endpoint: OpenAI-compatible API endpoint URL
            api_key: API key for authentication
            model: Model name to use
            max_tokens: Max tokens for responses
            context_size: Maximum context window (default 32k)
        """
        self.api_endpoint = api_endpoint
        self.api_key = api_key
        self.model = model
        self.max_tokens = max_tokens
        self.context_size = context_size
        self.results = []
        
        # Initialize OpenAI client with custom endpoint
        self.client = OpenAI(api_key=api_key, base_url=api_endpoint)

    def generate_lorem_ipsum(self, min_words: int = 100, max_words: int = 500) -> str:
        """Generate random English prose for context padding

        Uses realistic common words (not random letter strings) so the
        ~4 chars/token estimate in generate_context_padding stays accurate.
        Random lowercase strings tokenize at 2-5 chars/token and inflate
        the actual context well beyond the intended target.
        """
        word_pool = [
            "the", "be", "to", "of", "and", "a", "in", "that", "have", "it",
            "for", "not", "on", "with", "he", "as", "you", "do", "at", "this",
            "but", "his", "by", "from", "they", "we", "say", "her", "she", "or",
            "an", "will", "my", "one", "all", "would", "there", "their", "what",
            "so", "up", "out", "if", "about", "who", "get", "which", "go", "me",
            "when", "make", "can", "like", "time", "no", "just", "him", "know",
            "take", "people", "into", "year", "your", "good", "some", "could",
            "them", "see", "other", "than", "then", "now", "look", "only", "come",
            "its", "over", "think", "also", "back", "after", "use", "two", "how",
            "our", "work", "first", "well", "way", "even", "new", "want",
            "because", "any", "these", "give", "day", "most", "us", "system",
            "data", "model", "analysis", "process", "report", "value", "result",
            "function", "text", "context", "token", "sequence", "output", "input",
            "layer", "network", "training", "inference", "benchmark", "performance",
            "memory", "compute", "temperature", "sample", "prompt", "response",
            "request", "endpoint", "server", "client", "worker", "queue", "batch",
            "stream", "parse", "validate", "normalize", "serialize", "convert",
        ]
        sentence_end = ". "
        word_count = random.randint(min_words, max_words)
        sentences = []
        current = []

        for word_index in range(word_count):
            word = random.choice(word_pool)
            current.append(word)
            if (word_index + 1) % random.randint(12, 20) == 0:
                current[0] = current[0].capitalize()
                sentences.append(" ".join(current) + sentence_end)
                current = []

        if current:
            current[0] = current[0].capitalize()
            sentences.append(" ".join(current) + sentence_end)

        return "".join(sentences)

    def generate_context_padding(self, target_tokens: int = 20000) -> str:
        """
        Generate padding content to reach target token count
        English prose averages ~5 characters per token (measured against
        Llama-3.2/Qwen BPE tokenizers); random letter strings tokenize at
        2-5 chars/token and should not be used as filler.
        """
        chars_needed = target_tokens * 5
        current_chars = 0
        sections = []
        
        while current_chars < chars_needed:
            remaining = chars_needed - current_chars
            chunk_size = min(random.randint(500, 2000), remaining)
            section = self.generate_lorem_ipsum(
                min_words=chunk_size // 5,
                max_words=chunk_size // 3
            )
            sections.append(section)
            current_chars += len(section)
        
        return "\n\n".join(sections)

    def create_tool_definitions(self) -> list:
        """Create comprehensive tool definitions for testing"""
        return [
            {
                "type": "function",
                "function": {
                    "name": "analyze_text",
                    "description": "Analyzes provided text for sentiment, keywords, and readability",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": {
                                "type": "string",
                                "description": "The text to analyze"
                            },
                            "analyze_sentiment": {
                                "type": "boolean",
                                "description": "Whether to perform sentiment analysis"
                            },
                            "extract_keywords": {
                                "type": "boolean",
                                "description": "Whether to extract keywords"
                            }
                        },
                        "required": ["text"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_data",
                    "description": "Simulates fetching data from an external source",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "source": {
                                "type": "string",
                                "description": "Data source identifier"
                            },
                            "query": {
                                "type": "string",
                                "description": "Query parameters"
                            },
                            "format": {
                                "type": "string",
                                "enum": ["json", "csv", "xml"],
                                "description": "Desired output format"
                            }
                        },
                        "required": ["source", "query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate_metrics",
                    "description": "Calculates various statistical metrics",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "values": {
                                "type": "array",
                                "items": {"type": "number"},
                                "description": "Array of numerical values"
                            },
                            "metrics": {
                                "type": "array",
                                "items": {
                                    "type": "string",
                                    "enum": ["mean", "median", "std_dev", "min", "max"]
                                },
                                "description": "Which metrics to calculate"
                            }
                        },
                        "required": ["values", "metrics"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "generate_report",
                    "description": "Generates a comprehensive report based on provided data",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {
                                "type": "string",
                                "description": "Report title"
                            },
                            "sections": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Report section names"
                            },
                            "include_charts": {
                                "type": "boolean",
                                "description": "Whether to include charts"
                            },
                            "format": {
                                "type": "string",
                                "enum": ["pdf", "html", "markdown"],
                                "description": "Output format"
                            }
                        },
                        "required": ["title", "sections"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "process_image",
                    "description": "Processes and analyzes images",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "image_url": {
                                "type": "string",
                                "description": "URL of the image to process"
                            },
                            "operations": {
                                "type": "array",
                                "items": {
                                    "type": "string",
                                    "enum": ["resize", "filter", "ocr", "detect_objects"]
                                },
                                "description": "Image processing operations"
                            },
                            "output_format": {
                                "type": "string",
                                "description": "Output image format"
                            }
                        },
                        "required": ["image_url", "operations"]
                    }
                }
            }
        ]

    def test_basic_tool_calling(self) -> tuple[TestResult, str]:
        """Test 1: Basic tool calling with small prompt"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": "Please analyze the sentiment of this text: 'I absolutely love this product, it's amazing!'"
                    }
                ],
                tools=self.create_tool_definitions(),
                tool_choice="auto",
                max_tokens=self.max_tokens
            )
            
            has_tool_calls = any(
                hasattr(choice.message, 'tool_calls') and choice.message.tool_calls
                for choice in response.choices
            )
            
            if has_tool_calls:
                tool_name = response.choices[0].message.tool_calls[0].function.name
                return TestResult.PASS, f"Tool called: {tool_name}"
            else:
                return TestResult.PARTIAL, "No tool calls in response"
                
        except Exception as e:
            return TestResult.FAIL, f"Error: {str(e)}"

    def test_multiple_tool_calls(self) -> tuple[TestResult, str]:
        """Test 2: Multiple sequential tool calls"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "I need you to: "
                            "1. Analyze sentiment in 'This is great!' "
                            "2. Calculate metrics for values [1, 2, 3, 4, 5] "
                            "3. Generate a summary report"
                        )
                    }
                ],
                tools=self.create_tool_definitions(),
                tool_choice="auto",
                max_tokens=self.max_tokens
            )
            
            tool_calls = getattr(response.choices[0].message, 'tool_calls', None) or []
            
            if len(tool_calls) >= 2:
                return TestResult.PASS, f"Multiple tools called: {len(tool_calls)} calls"
            elif len(tool_calls) == 1:
                return TestResult.PARTIAL, "Only 1 tool called (expected multiple)"
            else:
                return TestResult.FAIL, "No tool calls detected"
                
        except Exception as e:
            return TestResult.FAIL, f"Error: {str(e)}"

    def test_large_context_with_tools(self, padding_tokens: int = 15000) -> tuple[TestResult, str]:
        """Test 3: Tool calling with large context (padding + instruction)"""
        try:
            padding = self.generate_context_padding(target_tokens=padding_tokens)
            
            prompt = f"""You have been provided with a large amount of background context below:

---BACKGROUND CONTEXT START---
{padding}
---BACKGROUND CONTEXT END---

Now, given this context, please:
1. Analyze the sentiment of: "The implementation is complex but effective"
2. Calculate statistical metrics for: [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
3. Generate a technical report with sections: ["Overview", "Architecture", "Performance", "Recommendations"]

Use the appropriate tools to accomplish these tasks."""

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                tools=self.create_tool_definitions(),
                tool_choice="auto",
                max_tokens=self.max_tokens
            )
            
            tool_calls = getattr(response.choices[0].message, 'tool_calls', None) or []
            
            if tool_calls:
                return TestResult.PASS, f"Tools called with large context: {len(tool_calls)} calls, ~{padding_tokens} context tokens"
            else:
                return TestResult.PARTIAL, "No tool calls with large context"
                
        except Exception as e:
            return TestResult.FAIL, f"Error with large context: {str(e)}"

    def test_forced_tool_calling(self) -> tuple[TestResult, str]:
        """Test 4: Forced tool calling (tool_choice='required')"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": "Please calculate metrics for [1, 2, 3, 4, 5]"
                    }
                ],
                tools=self.create_tool_definitions(),
                tool_choice="required",
                max_tokens=self.max_tokens
            )
            
            tool_calls = getattr(response.choices[0].message, 'tool_calls', None) or []
            
            if tool_calls:
                return TestResult.PASS, f"Forced tool call successful: {tool_calls[0].function.name}"
            else:
                return TestResult.FAIL, "Forced tool calling failed"
                
        except Exception as e:
            return TestResult.FAIL, f"Error: {str(e)}"

    def test_specific_tool_forcing(self) -> tuple[TestResult, str]:
        """Test 5: Force specific tool with tool_choice"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": "Generate a report titled 'Q4 Analysis' with sections on revenue and expenses"
                    }
                ],
                tools=self.create_tool_definitions(),
                tool_choice={
                    "type": "function",
                    "function": {"name": "generate_report"}
                },
                max_tokens=self.max_tokens
            )
            
            tool_calls = getattr(response.choices[0].message, 'tool_calls', None) or []
            
            if tool_calls and tool_calls[0].function.name == "generate_report":
                return TestResult.PASS, "Specific tool forced successfully"
            else:
                return TestResult.FAIL, "Failed to force specific tool"
                
        except Exception as e:
            return TestResult.FAIL, f"Error: {str(e)}"

    def test_streaming_tool_calls(self) -> tuple[TestResult, str]:
        """Test 6: Tool calling with streaming (SSE) enabled"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": "Please analyze the sentiment of this text: 'This is absolutely fantastic!'"
                    }
                ],
                tools=self.create_tool_definitions(),
                tool_choice="auto",
                max_tokens=self.max_tokens,
                stream=True
            )

            collected = {}
            token_events = 0
            for chunk in response:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                for tc in getattr(delta, 'tool_calls', None) or []:
                    idx = tc.index
                    collected.setdefault(idx, {"name": "", "arguments": ""})
                    if tc.function:
                        if tc.function.name:
                            collected[idx]["name"] += tc.function.name
                        if tc.function.arguments:
                            collected[idx]["arguments"] += tc.function.arguments
                if delta.content:
                    token_events += 1

            if not collected:
                return TestResult.FAIL, "No tool calls streamed"
            names = {v["name"] for v in collected.values()}
            return TestResult.PASS, f"Streamed tool calls: {len(collected)} ({', '.join(sorted(names))})"
        except Exception as e:
            return TestResult.FAIL, f"Error: {str(e)}"

    def test_tool_parameter_validation(self) -> tuple[TestResult, str]:
        """Test 6: Tool parameter extraction and validation"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Fetch data from source 'weather_api' with query 'city=NYC' in json format. "
                            "Also calculate mean, median, and std_dev for values [5, 10, 15, 20, 25]"
                        )
                    }
                ],
                tools=self.create_tool_definitions(),
                tool_choice="auto",
                max_tokens=self.max_tokens
            )
            
            tool_calls = getattr(response.choices[0].message, 'tool_calls', None) or []
            
            if not tool_calls:
                return TestResult.FAIL, "No tool calls generated"
            
            # Validate parameter extraction
            all_params_valid = True
            for tool_call in tool_calls:
                try:
                    params = json.loads(tool_call.function.arguments)
                    if not params:
                        all_params_valid = False
                except:
                    all_params_valid = False
            
            if all_params_valid:
                return TestResult.PASS, f"Tool parameters extracted: {len(tool_calls)} valid calls"
            else:
                return TestResult.PARTIAL, "Some tool parameters invalid or missing"
                
        except Exception as e:
            return TestResult.FAIL, f"Error: {str(e)}"

    def test_no_tool_hallucination(self) -> tuple[TestResult, str]:
        """Test 7: Ensure model doesn't hallucinate non-existent tools"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": "Please list all available tools and their descriptions"
                    }
                ],
                tools=self.create_tool_definitions(),
                tool_choice="auto",
                max_tokens=self.max_tokens
            )
            
            tool_calls = getattr(response.choices[0].message, 'tool_calls', None) or []
            
            valid_tools = {
                "analyze_text", "fetch_data", "calculate_metrics", 
                "generate_report", "process_image"
            }
            
            if tool_calls:
                called_tools = {tc.function.name for tc in tool_calls}
                hallucinated = called_tools - valid_tools
                
                if hallucinated:
                    return TestResult.FAIL, f"Model hallucinated tools: {hallucinated}"
                else:
                    return TestResult.PASS, "All called tools are defined"
            else:
                return TestResult.PASS, "No tool calls (no hallucination)"
                
        except Exception as e:
            return TestResult.FAIL, f"Error: {str(e)}"

    def test_connection_and_auth(self) -> tuple[TestResult, str]:
        """Test 0: Connection and authentication"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "Say 'OK'"}],
                max_tokens=10
            )
            return TestResult.PASS, "Connection and auth successful"
        except APIConnectionError as e:
            return TestResult.FAIL, f"Connection error: {str(e)}"
        except APIError as e:
            return TestResult.FAIL, f"Auth/API error: {str(e)}"
        except Exception as e:
            return TestResult.FAIL, f"Unexpected error: {str(e)}"

    def run_all_tests(self) -> None:
        """Run all test suite"""
        print("\n" + "="*80)
        print(f"OpenAI Tool Call Stress Tester")
        print("="*80)
        print(f"🔧 Endpoint: {self.api_endpoint}")
        print(f"🤖 Model: {self.model}")
        print(f"📚 Context Limit: {self.context_size}k tokens")
        print(f"⏱️  Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*80 + "\n")

        tests = [
            ("Connection & Auth", self.test_connection_and_auth),
            ("Basic Tool Calling", self.test_basic_tool_calling),
            ("Multiple Tool Calls", self.test_multiple_tool_calls),
            ("Large Context + Tools (15k)", lambda: self.test_large_context_with_tools(15000)),
            ("Large Context + Tools (25k)", lambda: self.test_large_context_with_tools(25000)),
            ("Forced Tool Calling", self.test_forced_tool_calling),
            ("Specific Tool Forcing", self.test_specific_tool_forcing),
            ("Streaming Tool Calls", self.test_streaming_tool_calls),
            ("Parameter Validation", self.test_tool_parameter_validation),
            ("No Tool Hallucination", self.test_no_tool_hallucination),
        ]

        passed = 0
        failed = 0
        partial = 0

        for test_name, test_func in tests:
            try:
                result, message = test_func()
                self.results.append((test_name, result, message))
                
                symbol = result.value
                if result == TestResult.PASS:
                    passed += 1
                    print(f"{symbol} {test_name}: {message}")
                elif result == TestResult.FAIL:
                    failed += 1
                    print(f"{symbol} {test_name}: {message}")
                else:
                    partial += 1
                    print(f"{symbol} {test_name}: {message}")
                    
            except Exception as e:
                failed += 1
                self.results.append((test_name, TestResult.FAIL, str(e)))
                print(f"✗ {test_name}: {str(e)}")

        print("\n" + "="*80)
        print(f"📊 Results Summary")
        print("="*80)
        print(f"✓ Passed:  {passed}")
        print(f"✗ Failed:  {failed}")
        print(f"~ Partial: {partial}")
        print(f"📈 Total:  {len(tests)}")
        
        success_rate = (passed / len(tests)) * 100 if tests else 0
        print(f"🎯 Success Rate: {success_rate:.1f}%")
        print("="*80 + "\n")

        # Export results as JSON
        self.export_results()

    def export_results(self, filename: str = "tool_call_test_results.json") -> None:
        """Export test results to JSON"""
        results_data = {
            "timestamp": datetime.now().isoformat(),
            "endpoint": self.api_endpoint,
            "model": self.model,
            "context_limit": self.context_size,
            "tests": [
                {
                    "name": name,
                    "status": result.name,
                    "message": message
                }
                for name, result, message in self.results
            ]
        }
        
        try:
            with open(filename, 'w') as f:
                json.dump(results_data, f, indent=2)
            print(f"📁 Results exported to: {filename}")
        except Exception as e:
            print(f"⚠️  Failed to export results: {e}")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="OpenAI-Compatible Endpoint Tool Call Stress Tester"
    )
    parser.add_argument(
        "--endpoint",
        required=True,
        help="OpenAI-compatible API endpoint (e.g., https://api.openai.com/v1)"
    )
    parser.add_argument(
        "--api-key",
        required=True,
        help="API key for authentication"
    )
    parser.add_argument(
        "--model",
        default="gpt-4",
        help="Model name (default: gpt-4)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2000,
        help="Max tokens per response (default: 2000)"
    )
    parser.add_argument(
        "--context-size",
        type=int,
        default=32,
        help="Context window size in thousands (default: 32)"
    )
    
    args = parser.parse_args()
    
    tester = OpenAIToolCallTester(
        api_endpoint=args.endpoint,
        api_key=args.api_key,
        model=args.model,
        max_tokens=args.max_tokens,
        context_size=args.context_size
    )
    
    tester.run_all_tests()


if __name__ == "__main__":
    main()