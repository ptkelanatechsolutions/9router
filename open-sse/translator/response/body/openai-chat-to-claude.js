import { register } from "../../index.js";
import { FORMATS } from "../../formats.js";
import { CLAUDE_BLOCK } from "../../schema/blocks.js";
import { CLAUDE_STOP } from "../../schema/finishReasons.js";
import { ROLE } from "../../schema/roles.js";

// Convert OpenAI Chat Completions non-streaming body → Anthropic Messages body.
//
// This is the inverse of the streaming openai-to-claude.js chunk translator, but
// for whole-body responses (the `Response.json()` result, not the SSE stream).
//
// Without this, Claude clients routed to OpenAI/Gemini/Kiro/etc. backends with
// `stream: false` receive raw OpenAI JSON instead of Anthropic Messages shape,
// which the Anthropic SDK cannot parse.
//
// Input (OpenAI Chat Completions body):
//   {
//     id, object: "chat.completion", created, model,
//     choices: [{ index, message: { role, content, tool_calls?, reasoning_content? }, finish_reason }],
//     usage?: { prompt_tokens, completion_tokens, total_tokens }
//   }
//
// Output (Anthropic Messages body):
//   {
//     id, type: "message", role: "assistant", model,
//     content: [{ type: "text"|"thinking"|"tool_use", ... }],
//     stop_reason, stop_sequence: null,
//     usage: { input_tokens, output_tokens }
//   }

/**
 * Map OpenAI finish_reason → Claude stop_reason.
 * Mirrors streaming openai-to-claude.js finish mapping.
 */
function mapFinishReason(openaiReason) {
  switch (openaiReason) {
    case "stop":
      return CLAUDE_STOP.END_TURN;
    case "length":
      return CLAUDE_STOP.MAX_TOKENS;
    case "tool_calls":
      return CLAUDE_STOP.TOOL_USE;
    case "content_filter":
      return CLAUDE_STOP.END_TURN;
    case "pause_turn":
      return "pause_turn";
    case "refusal":
      return "refusal";
    default:
      return CLAUDE_STOP.END_TURN;
  }
}

/**
 * Convert a single tool_call from OpenAI format to Claude tool_use content block.
 *
 * OpenAI tool_call: { id, type: "function", function: { name, arguments: "<json string>" } }
 * Claude tool_use:  { type: "tool_use", id, name, input: { ... } }
 */
function convertToolCallToClaudeBlock(tc) {
  let input = {};
  if (typeof tc.function?.arguments === "string" && tc.function.arguments.length > 0) {
    try {
      input = JSON.parse(tc.function.arguments);
    } catch {
      // Malformed JSON — preserve as raw string in a fallback field so callers can see it.
      input = { _raw_arguments: tc.function.arguments };
    }
  }
  return {
    type: CLAUDE_BLOCK.TOOL_USE,
    id: tc.id || `toolu_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
    name: tc.function?.name || "",
    input
  };
}

/**
 * Build Anthropic Messages content[] from OpenAI message fields.
 * Handles text, reasoning_content, tool_calls.
 */
function buildClaudeContent(message) {
  const blocks = [];

  // Thinking/reasoning first (matches streaming behavior)
  if (message.reasoning_content && typeof message.reasoning_content === "string") {
    blocks.push({
      type: CLAUDE_BLOCK.THINKING,
      thinking: message.reasoning_content,
      signature: "reasoning_content"  // marker that this came from reasoning_content, not native thinking
    });
  }

  // Text content — can be string or array of parts
  if (message.content !== null && message.content !== undefined) {
    if (typeof message.content === "string") {
      if (message.content.length > 0) {
        blocks.push({ type: CLAUDE_BLOCK.TEXT, text: message.content });
      }
    } else if (Array.isArray(message.content)) {
      for (const part of message.content) {
        if (typeof part === "string") {
          if (part.length > 0) blocks.push({ type: CLAUDE_BLOCK.TEXT, text: part });
          continue;
        }
        if (!part || typeof part !== "object") continue;
        if (part.type === "text" && typeof part.text === "string") {
          blocks.push({ type: CLAUDE_BLOCK.TEXT, text: part.text });
        } else if (part.type === "image_url" && part.image_url?.url) {
          // Convert OpenAI image_url → Anthropic image block (base64 or url).
          const url = part.image_url.url;
          if (url.startsWith("data:")) {
            // data:<mime>;base64,<payload>
            const match = /^data:([^;]+);base64,(.+)$/.exec(url);
            if (match) {
              blocks.push({
                type: CLAUDE_BLOCK.IMAGE,
                source: { type: "base64", media_type: match[1], data: match[2] }
              });
            }
          } else {
            blocks.push({
              type: CLAUDE_BLOCK.IMAGE,
              source: { type: "url", url }
            });
          }
        }
      }
    }
  }

  // Tool calls
  if (Array.isArray(message.tool_calls) && message.tool_calls.length > 0) {
    for (const tc of message.tool_calls) {
      blocks.push(convertToolCallToClaudeBlock(tc));
    }
  }

  // Anthropic Messages body requires at least one content block. If the model
  // emitted nothing (rare), include an empty text block to satisfy schema.
  if (blocks.length === 0) {
    blocks.push({ type: CLAUDE_BLOCK.TEXT, text: "" });
  }

  return blocks;
}

/**
 * Convert OpenAI Chat usage → Anthropic usage.
 *
 * OpenAI usage: { prompt_tokens, completion_tokens, total_tokens,
 *                  prompt_tokens_details?: { cached_tokens },
 *                  completion_tokens_details?: { reasoning_tokens } }
 * Anthropic usage: { input_tokens, output_tokens,
 *                    cache_read_input_tokens?, cache_creation_input_tokens? }
 *
 * Cache fields are best-effort: cached_tokens from prompt_tokens_details maps
 * to cache_read_input_tokens. Anthropic doesn't have a direct reasoning_tokens
 * field but Claude Code clients can derive it from content blocks.
 */
function convertUsage(openaiUsage) {
  if (!openaiUsage || typeof openaiUsage !== "object") return null;
  const usage = {
    input_tokens: openaiUsage.prompt_tokens || 0,
    output_tokens: openaiUsage.completion_tokens || 0
  };
  if (openaiUsage.prompt_tokens_details?.cached_tokens) {
    usage.cache_read_input_tokens = openaiUsage.prompt_tokens_details.cached_tokens;
  }
  return usage;
}

/**
 * Convert an OpenAI Chat Completions non-streaming body into an Anthropic Messages body.
 *
 * @param {object} body - OpenAI Chat Completions response body
 * @param {object} _state - Unused for body translators (kept for API parity with chunk translators)
 * @returns {object} Anthropic Messages response body
 */
export function openaiChatToClaudeBody(body, _state = null) {
  if (!body || typeof body !== "object") return body;

  // Pass through if it's already in Anthropic Messages shape (defensive — some
  // providers return their native format even when the request was translated).
  if (body.type === "message" && Array.isArray(body.content)) {
    return body;
  }

  const choice = body.choices?.[0];
  if (!choice) {
    // No choice — return minimal Anthropic-shaped body
    return {
      id: body.id || `msg_${Date.now()}`,
      type: "message",
      role: ROLE.ASSISTANT,
      model: body.model || "",
      content: [{ type: CLAUDE_BLOCK.TEXT, text: "" }],
      stop_reason: CLAUDE_STOP.END_TURN,
      stop_sequence: null,
      usage: convertUsage(body.usage) || { input_tokens: 0, output_tokens: 0 }
    };
  }

  const content = buildClaudeContent(choice.message || {});

  // Restore original tool name if it was prefixed during cloaking (input side).
  // toolNameMap may be on body._toolNameMap (set by translateRequest for
  // providers with cloakToolsOnOAuth quirk). Reverse-map only if present.
  const toolNameMap = body._toolNameMap;
  if (toolNameMap && toolNameMap.size > 0) {
    for (const block of content) {
      if (block.type === CLAUDE_BLOCK.TOOL_USE && block.name) {
        const original = toolNameMap.get(block.name);
        if (original) block.name = original;
      }
    }
  }

  // Strip marker-style tool name prefix that streaming translator uses for
  // OAuth cloaking. Body translator doesn't normally see OAuth flow, but
  // defensive — match streaming behavior for round-trip consistency.
  const CLAUDE_OAUTH_TOOL_PREFIX = "proxy_";
  for (const block of content) {
    if (block.type === CLAUDE_BLOCK.TOOL_USE && block.name?.startsWith(CLAUDE_OAUTH_TOOL_PREFIX)) {
      block.name = block.name.slice(CLAUDE_OAUTH_TOOL_PREFIX.length);
    }
  }

  return {
    id: body.id || `msg_${Date.now()}`,
    type: "message",
    role: ROLE.ASSISTANT,
    model: body.model || "",
    content,
    stop_reason: mapFinishReason(choice.finish_reason),
    stop_sequence: null,
    usage: convertUsage(body.usage) || { input_tokens: 0, output_tokens: 0 }
  };
}

// Register translator — invoked when source is OpenAI Chat and client target is Claude.
register(FORMATS.OPENAI, FORMATS.CLAUDE, null, openaiChatToClaudeBody, { isBody: true });