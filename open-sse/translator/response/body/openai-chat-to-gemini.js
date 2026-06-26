import { register } from "../../index.js";
import { FORMATS } from "../../formats.js";
import { GEMINI_ROLE } from "../../schema/roles.js";
import { GEMINI_FINISH } from "../../schema/finishReasons.js";

// Convert OpenAI Chat Completions non-streaming body → Gemini/Antigravity body.
//
// Gemini response shape (non-streaming):
//   {
//     candidates: [{
//       content: { role: "model", parts: [{ text } | { functionCall: { name, args } } | { thought: true, text }] },
//       finishReason: "STOP" | "MAX_TOKENS" | "SAFETY" | ...
//     }],
//     modelVersion, responseId, usageMetadata: { promptTokenCount, candidatesTokenCount, totalTokenCount }
//   }
//
// Used for: source=OpenAI → client=GEMINI / GEMINI_CLI / ANTIGRAVITY / VERTEX.

/**
 * Map OpenAI finish_reason → Gemini finishReason.
 */
function mapFinishReason(openaiReason, hasToolCalls) {
  switch (openaiReason) {
    case "stop":
      // If tool calls present, Gemini API uses STOP too — but we map tool_calls to STOP
      return hasToolCalls ? GEMINI_FINISH.STOP : GEMINI_FINISH.STOP;
    case "length":
      return GEMINI_FINISH.MAX_TOKENS;
    case "tool_calls":
      return GEMINI_FINISH.STOP;
    case "content_filter":
      return GEMINI_FINISH.SAFETY;
    default:
      return GEMINI_FINISH.STOP;
  }
}

/**
 * Convert OpenAI message content to Gemini parts[].
 * Handles text, reasoning_content → thought, tool_calls → functionCall.
 */
function buildGeminiParts(message) {
  const parts = [];

  // Thinking/reasoning → thought part (matches Gemini's native thinking pattern)
  if (message.reasoning_content && typeof message.reasoning_content === "string") {
    parts.push({ thought: true, text: message.reasoning_content });
  }

  // Text content
  if (message.content !== null && message.content !== undefined) {
    if (typeof message.content === "string") {
      if (message.content.length > 0) parts.push({ text: message.content });
    } else if (Array.isArray(message.content)) {
      for (const part of message.content) {
        if (typeof part === "string") {
          if (part.length > 0) parts.push({ text: part });
          continue;
        }
        if (!part || typeof part !== "object") continue;
        if (part.type === "text" && typeof part.text === "string") {
          parts.push({ text: part.text });
        } else if (part.type === "image_url" && part.image_url?.url) {
          const url = part.image_url.url;
          // Convert data URI → inlineData; pass URLs as text placeholder (Gemini native expects inlineData).
          if (url.startsWith("data:")) {
            const match = /^data:([^;]+);base64,(.+)$/.exec(url);
            if (match) {
              parts.push({
                inlineData: { mimeType: match[1], data: match[2] }
              });
            }
          } else {
            // Gemini API doesn't accept URL images in inlineData — preserve as text marker
            parts.push({ text: `[Image: ${url}]` });
          }
        }
      }
    }
  }

  // Tool calls → functionCall
  if (Array.isArray(message.tool_calls) && message.tool_calls.length > 0) {
    for (let i = 0; i < message.tool_calls.length; i++) {
      const tc = message.tool_calls[i];
      let args = {};
      if (typeof tc.function?.arguments === "string" && tc.function.arguments.length > 0) {
        try {
          args = JSON.parse(tc.function.arguments);
        } catch {
          args = { _raw: tc.function.arguments };
        }
      }
      parts.push({
        functionCall: { name: tc.function?.name || "", args }
      });
    }
  }

  // Gemini requires at least one part per candidate content
  if (parts.length === 0) {
    parts.push({ text: "" });
  }

  return parts;
}

/**
 * Convert OpenAI usage → Gemini usageMetadata.
 */
function convertUsage(openaiUsage) {
  if (!openaiUsage || typeof openaiUsage !== "object") return undefined;
  const usageMetadata = {
    promptTokenCount: openaiUsage.prompt_tokens || 0,
    candidatesTokenCount: openaiUsage.completion_tokens || 0,
    totalTokenCount: openaiUsage.total_tokens || 0
  };
  if (openaiUsage.completion_tokens_details?.reasoning_tokens) {
    usageMetadata.thoughtsTokenCount = openaiUsage.completion_tokens_details.reasoning_tokens;
  }
  if (openaiUsage.prompt_tokens_details?.cached_tokens) {
    usageMetadata.cachedContentTokenCount = openaiUsage.prompt_tokens_details.cached_tokens;
  }
  return usageMetadata;
}

/**
 * Convert OpenAI Chat Completions non-streaming body into a Gemini-shaped body.
 *
 * Returns the body in the format Gemini/Antigravity clients expect:
 *   { candidates: [...], modelVersion, responseId, usageMetadata }
 *
 * @param {object} body - OpenAI Chat Completions response body
 * @param {object} _state - Unused (kept for API parity with chunk translators)
 * @returns {object} Gemini-shaped response body
 */
export function openaiChatToGeminiBody(body, _state = null) {
  if (!body || typeof body !== "object") return body;

  // Pass through if it's already Gemini-shaped (defensive)
  if (body.candidates && Array.isArray(body.candidates)) {
    return body;
  }

  const choice = body.choices?.[0];
  if (!choice) {
    return {
      candidates: [{
        content: { role: GEMINI_ROLE.MODEL, parts: [{ text: "" }] },
        finishReason: GEMINI_FINISH.STOP
      }],
      modelVersion: body.model || "",
      responseId: `resp_${Date.now()}`
    };
  }

  const hasToolCalls = Array.isArray(choice.message?.tool_calls) && choice.message.tool_calls.length > 0;
  const parts = buildGeminiParts(choice.message || {});

  const candidate = {
    content: { role: GEMINI_ROLE.MODEL, parts },
    finishReason: mapFinishReason(choice.finish_reason, hasToolCalls)
  };

  const result = {
    candidates: [candidate],
    modelVersion: body.model || "",
    responseId: (body.id || `resp_${Date.now()}`).replace(/^chatcmpl-/, "")
  };

  const usageMetadata = convertUsage(body.usage);
  if (usageMetadata) result.usageMetadata = usageMetadata;

  return result;
}

// Register for all Gemini-family client targets.
// Wire-level response shape is identical between Gemini, Gemini CLI, Antigravity,
// and Vertex — only the request-side wrappers differ.
register(FORMATS.OPENAI, FORMATS.GEMINI, null, openaiChatToGeminiBody, { isBody: true });
register(FORMATS.OPENAI, FORMATS.GEMINI_CLI, null, openaiChatToGeminiBody, { isBody: true });
register(FORMATS.OPENAI, FORMATS.ANTIGRAVITY, null, openaiChatToGeminiBody, { isBody: true });
register(FORMATS.OPENAI, FORMATS.VERTEX, null, openaiChatToGeminiBody, { isBody: true });