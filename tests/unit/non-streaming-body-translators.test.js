// Body translator tests for Phase 1 (Bug R1 fix).
// Verifies the non-streaming response registry + pivot-through-OpenAI dispatch.
import { describe, it, expect } from "vitest";
// Side-effect imports — trigger register() calls for all translators.
import "../../open-sse/translator/index.js";
import { translateBodyResponse } from "../../open-sse/translator/index.js";
import { FORMATS } from "../../open-sse/translator/formats.js";

describe("Body translator: OpenAI → Claude (Bug R1 critical fix)", () => {
  it("converts basic text response to Anthropic Messages shape", () => {
    const openaiBody = {
      id: "chatcmpl-abc123",
      object: "chat.completion",
      created: 1700000000,
      model: "gpt-4o",
      choices: [{
        index: 0,
        message: { role: "assistant", content: "Hello world" },
        finish_reason: "stop"
      }],
      usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 }
    };

    const claudeBody = translateBodyResponse(FORMATS.OPENAI, FORMATS.CLAUDE, openaiBody);

    // Anthropic Messages required fields
    expect(claudeBody.type).toBe("message");
    expect(claudeBody.role).toBe("assistant");
    expect(claudeBody.stop_reason).toBe("end_turn");
    expect(claudeBody.stop_sequence).toBeNull();
    expect(claudeBody.id).toBe("chatcmpl-abc123");

    // content[] is Anthropic-shaped
    expect(Array.isArray(claudeBody.content)).toBe(true);
    expect(claudeBody.content).toHaveLength(1);
    expect(claudeBody.content[0].type).toBe("text");
    expect(claudeBody.content[0].text).toBe("Hello world");

    // usage maps input/output tokens
    expect(claudeBody.usage.input_tokens).toBe(10);
    expect(claudeBody.usage.output_tokens).toBe(5);
  });

  it("converts tool_calls to Anthropic tool_use blocks", () => {
    const openaiBody = {
      id: "chatcmpl-xyz",
      object: "chat.completion",
      created: 1700000000,
      model: "gpt-4o",
      choices: [{
        index: 0,
        message: {
          role: "assistant",
          content: null,
          tool_calls: [{
            id: "call_abc",
            type: "function",
            function: {
              name: "get_weather",
              arguments: '{"city":"NYC"}'
            }
          }]
        },
        finish_reason: "tool_calls"
      }]
    };

    const claudeBody = translateBodyResponse(FORMATS.OPENAI, FORMATS.CLAUDE, openaiBody);

    expect(claudeBody.stop_reason).toBe("tool_use");
    expect(claudeBody.content).toHaveLength(1);
    expect(claudeBody.content[0].type).toBe("tool_use");
    expect(claudeBody.content[0].id).toBe("call_abc");
    expect(claudeBody.content[0].name).toBe("get_weather");
    expect(claudeBody.content[0].input).toEqual({ city: "NYC" });
  });

  it("preserves reasoning_content as Anthropic thinking block", () => {
    const openaiBody = {
      id: "chatcmpl-r1",
      object: "chat.completion",
      created: 1700000000,
      model: "o1",
      choices: [{
        index: 0,
        message: {
          role: "assistant",
          content: "Final answer",
          reasoning_content: "Let me think step by step..."
        },
        finish_reason: "stop"
      }],
      usage: {
        prompt_tokens: 5,
        completion_tokens: 20,
        total_tokens: 25,
        completion_tokens_details: { reasoning_tokens: 15 }
      }
    };

    const claudeBody = translateBodyResponse(FORMATS.OPENAI, FORMATS.CLAUDE, openaiBody);

    // Thinking block comes first, then text
    expect(claudeBody.content).toHaveLength(2);
    expect(claudeBody.content[0].type).toBe("thinking");
    expect(claudeBody.content[0].thinking).toBe("Let me think step by step...");
    expect(claudeBody.content[1].type).toBe("text");
    expect(claudeBody.content[1].text).toBe("Final answer");
  });

  it("maps length finish_reason to max_tokens", () => {
    const openaiBody = {
      id: "x", object: "chat.completion", created: 0, model: "gpt-4",
      choices: [{ index: 0, message: { role: "assistant", content: "truncated" }, finish_reason: "length" }]
    };
    const result = translateBodyResponse(FORMATS.OPENAI, FORMATS.CLAUDE, openaiBody);
    expect(result.stop_reason).toBe("max_tokens");
  });

  it("maps content_filter to end_turn (preserves Anthropic semantics)", () => {
    const openaiBody = {
      id: "x", object: "chat.completion", created: 0, model: "gpt-4",
      choices: [{ index: 0, message: { role: "assistant", content: "filtered" }, finish_reason: "content_filter" }]
    };
    const result = translateBodyResponse(FORMATS.OPENAI, FORMATS.CLAUDE, openaiBody);
    expect(result.stop_reason).toBe("end_turn");
  });

  it("returns body unchanged when source and target formats match", () => {
    const openaiBody = {
      id: "x", object: "chat.completion", created: 0, model: "gpt-4",
      choices: [{ index: 0, message: { role: "assistant", content: "hi" }, finish_reason: "stop" }]
    };
    expect(translateBodyResponse(FORMATS.OPENAI, FORMATS.OPENAI, openaiBody)).toBe(openaiBody);
  });

  it("pivots through OpenAI when only OpenAI-target translator is registered", () => {
    // target=KIRO, source=CLAUDE — no direct body translator.
    // Step 1 (kiro → openai): no body translator registered yet, so passthrough.
    // Step 2 (openai → claude): openaiChatToClaudeBody is registered, runs on the body.
    // Result: a Claude-shaped body. Pivot works as designed.
    const body = { whatever: true };
    const result = translateBodyResponse(FORMATS.KIRO, FORMATS.CLAUDE, body);
    expect(result.type).toBe("message");
    expect(result.role).toBe("assistant");
    expect(result.content).toBeDefined();
  });
});

describe("Body translator: Claude → OpenAI (existing behavior preserved)", () => {
  it("converts Anthropic Messages body to OpenAI Chat Completions", () => {
    const claudeBody = {
      id: "msg_1",
      type: "message",
      role: "assistant",
      model: "claude-opus-4-6",
      content: [
        { type: "text", text: "Hello there" },
        { type: "tool_use", id: "tu_1", name: "search", input: { q: "x" } }
      ],
      stop_reason: "tool_use",
      usage: { input_tokens: 8, output_tokens: 4 }
    };

    const openaiBody = translateBodyResponse(FORMATS.CLAUDE, FORMATS.OPENAI, claudeBody);

    expect(openaiBody.object).toBe("chat.completion");
    expect(openaiBody.model).toBe("claude-opus-4-6");
    expect(openaiBody.choices).toHaveLength(1);
    expect(openaiBody.choices[0].finish_reason).toBe("tool_calls");
    expect(openaiBody.choices[0].message.content).toBe("Hello there");
    expect(openaiBody.choices[0].message.tool_calls).toHaveLength(1);
    expect(openaiBody.choices[0].message.tool_calls[0].function.name).toBe("search");
    expect(openaiBody.choices[0].message.tool_calls[0].function.arguments).toBe('{"q":"x"}');
    expect(openaiBody.usage.prompt_tokens).toBe(8);
    expect(openaiBody.usage.completion_tokens).toBe(4);
  });
});

describe("Body translator: Gemini → OpenAI (existing behavior preserved)", () => {
  it("converts Gemini response to OpenAI Chat Completions", () => {
    const geminiBody = {
      candidates: [{
        content: {
          role: "model",
          parts: [
            { text: "Gemini answer" },
            { functionCall: { name: "search", args: { q: "test" } } }
          ]
        },
        finishReason: "STOP"
      }],
      modelVersion: "gemini-2.5-pro",
      responseId: "resp_abc",
      usageMetadata: {
        promptTokenCount: 12,
        candidatesTokenCount: 6,
        totalTokenCount: 18
      }
    };

    const openaiBody = translateBodyResponse(FORMATS.GEMINI, FORMATS.OPENAI, geminiBody);

    expect(openaiBody.object).toBe("chat.completion");
    expect(openaiBody.model).toBe("gemini-2.5-pro");
    expect(openaiBody.choices[0].message.content).toBe("Gemini answer");
    expect(openaiBody.choices[0].message.tool_calls).toHaveLength(1);
    expect(openaiBody.choices[0].message.tool_calls[0].function.name).toBe("search");
    expect(openaiBody.choices[0].finish_reason).toBe("tool_calls");
    expect(openaiBody.usage.prompt_tokens).toBe(12);
    expect(openaiBody.usage.completion_tokens).toBe(6);
  });
});

describe("Body translator: pivot through OpenAI for missing pairs", () => {
  it("pivots Responses → OpenAI via Responses translator", () => {
    // Backend returns OpenAI shape, client expects Responses shape
    const openaiBody = {
      id: "chatcmpl-pivot",
      object: "chat.completion",
      created: 1700000000,
      model: "gpt-4o",
      choices: [{
        index: 0,
        message: { role: "assistant", content: "pivoted content" },
        finish_reason: "stop"
      }],
      usage: { prompt_tokens: 5, completion_tokens: 8, total_tokens: 13 }
    };

    const responsesBody = translateBodyResponse(FORMATS.OPENAI, FORMATS.OPENAI_RESPONSES, openaiBody);

    expect(responsesBody.object).toBe("response");
    expect(responsesBody.output).toBeDefined();
    expect(responsesBody.output.length).toBeGreaterThan(0);
    // First item should be the message with output_text
    const messageItem = responsesBody.output.find(item => item.type === "message");
    expect(messageItem).toBeDefined();
    expect(messageItem.role).toBe("assistant");
    expect(messageItem.content[0].text).toBe("pivoted content");
    expect(responsesBody.usage.input_tokens).toBe(5);
    expect(responsesBody.usage.output_tokens).toBe(8);
  });
});

describe("Body translator: same-format pass-through", () => {
  it("returns body unchanged when source equals target", () => {
    const body = { some: "shape" };
    expect(translateBodyResponse(FORMATS.CLAUDE, FORMATS.CLAUDE, body)).toBe(body);
    expect(translateBodyResponse(FORMATS.GEMINI, FORMATS.GEMINI, body)).toBe(body);
    expect(translateBodyResponse(FORMATS.OPENAI_RESPONSES, FORMATS.OPENAI_RESPONSES, body)).toBe(body);
  });
});