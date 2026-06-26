import { register } from "../../index.js";
import { FORMATS } from "../../formats.js";
import { CLAUDE_BLOCK } from "../../schema/blocks.js";
import { ROLE } from "../../schema/roles.js";
import { toOpenAIFinish } from "../../concerns/finishReason.js";
import { OPENAI_FINISH } from "../../schema/finishReasons.js";

// Convert Anthropic Messages non-streaming body → OpenAI Chat Completions body.
//
// Extracted from the hard-coded translateNonStreamingResponse() helper that
// lived in nonStreamingHandler.js (Bug R1). Now registered in the same
// responseRegistry so dispatch logic in translator/index.js can pick it up.
//
// Input (Anthropic Messages body):
//   { id, type: "message", role: "assistant",
//     content: [{ type: "text"|"thinking"|"tool_use", ... }],
//     stop_reason, stop_sequence, model,
//     usage: { input_tokens, output_tokens } }
//
// Output (OpenAI Chat Completions body):
//   { id, object: "chat.completion", created, model,
//     choices: [{ index, message: { role, content, tool_calls?, reasoning_content? }, finish_reason }],
//     usage: { prompt_tokens, completion_tokens, total_tokens } }

/**
 * Convert Claude content blocks to an OpenAI message.
 */
function buildOpenAIMessage(content) {
  const message = { role: ROLE.ASSISTANT };
  let textContent = "";
  let thinkingContent = "";
  const toolCalls = [];

  for (const block of (content || [])) {
    if (!block || typeof block !== "object") continue;

    switch (block.type) {
      case CLAUDE_BLOCK.TEXT:
        // Strip markdown code block markers (e.g. kimi wraps JSON in ```json...```)
        textContent += (block.text || "")
          .replace(/^\s*```\s*json\s*\n?/i, "")
          .replace(/\n?\s*```\s*$/i, "");
        break;
      case CLAUDE_BLOCK.THINKING:
        thinkingContent += block.thinking || "";
        break;
      case CLAUDE_BLOCK.TOOL_USE:
        toolCalls.push({
          id: block.id,
          type: "function",
          function: {
            name: block.name,
            arguments: JSON.stringify(block.input || {})
          }
        });
        break;
      // Image/document blocks: not preserved in OpenAI Chat body (no equivalent field).
      // They're preserved in streaming via translation; non-streaming has no place for them.
      default:
        break;
    }
  }

  if (textContent) message.content = textContent;
  if (thinkingContent) message.reasoning_content = thinkingContent;
  if (toolCalls.length > 0) message.tool_calls = toolCalls;
  if (!message.content && !message.tool_calls) message.content = "";

  return { message, toolCalls };
}

/**
 * Convert Claude usage → OpenAI usage.
 */
function convertUsage(claudeUsage) {
  if (!claudeUsage || typeof claudeUsage !== "object") return null;
  const result = {
    prompt_tokens: claudeUsage.input_tokens || 0,
    completion_tokens: claudeUsage.output_tokens || 0,
    total_tokens: (claudeUsage.input_tokens || 0) + (claudeUsage.output_tokens || 0)
  };
  if (claudeUsage.cache_read_input_tokens) {
    result.prompt_tokens_details = { cached_tokens: claudeUsage.cache_read_input_tokens };
  }
  return result;
}

/**
 * Convert Anthropic Messages non-streaming body into OpenAI Chat Completions body.
 *
 * @param {object} body - Anthropic Messages response body
 * @param {object} _state - Unused (kept for API parity)
 * @returns {object} OpenAI Chat Completions response body
 */
export function claudeToOpenAIBody(body, _state = null) {
  if (!body || typeof body !== "object") return body;

  // Pass through if it's already OpenAI Chat shape (defensive — some providers
  // return OpenAI-shaped bodies even when the request was translated to Claude).
  if (body.choices && Array.isArray(body.choices)) return body;

  // Pass through if content is not an array (likely a different non-Claude format)
  if (body.content && !Array.isArray(body.content)) return body;

  const { message, toolCalls } = buildOpenAIMessage(body.content || []);

  // Use toOpenAIFinish concern for consistency with streaming
  let finishReason = toOpenAIFinish(body.stop_reason, "claude");
  if (toolCalls.length > 0 && finishReason === OPENAI_FINISH.STOP) {
    finishReason = OPENAI_FINISH.TOOL_CALLS;
  }

  const result = {
    id: `chatcmpl-${body.id || Date.now()}`,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model: body.model || "claude",
    choices: [{ index: 0, message, finish_reason: finishReason }]
  };

  const usage = convertUsage(body.usage);
  if (usage) result.usage = usage;

  return result;
}

// Register translator — invoked when source is Claude and client target is OpenAI Chat.
register(FORMATS.CLAUDE, FORMATS.OPENAI, null, claudeToOpenAIBody, { isBody: true });