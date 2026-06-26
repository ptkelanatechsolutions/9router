import { register } from "../../index.js";
import { FORMATS } from "../../formats.js";
import { ROLE } from "../../schema/roles.js";
import { OPENAI_FINISH } from "../../schema/finishReasons.js";
import { toOpenAIFinish } from "../../concerns/finishReason.js";

// Convert Gemini/Antigravity non-streaming body → OpenAI Chat Completions body.
//
// Extracted from the hard-coded translateNonStreamingResponse() helper.
//
// Input (Gemini body):
//   { candidates: [{ content: { role: "model", parts: [...] }, finishReason }],
//     modelVersion, responseId, usageMetadata }
//
// Output (OpenAI Chat body):
//   { id, object: "chat.completion", created, model,
//     choices: [...], usage: {...} }

/**
 * Convert Gemini parts[] to an OpenAI message.
 * Mirrors streaming openai-to-antigravity.js but in reverse.
 */
function buildOpenAIMessageFromParts(parts) {
  const message = { role: ROLE.ASSISTANT };
  let textContent = "";
  let reasoningContent = "";
  const toolCalls = [];

  for (const part of (parts || [])) {
    if (!part || typeof part !== "object") continue;

    if (part.thought === true && part.text) {
      reasoningContent += part.text;
    } else if (part.text !== undefined && part.text !== null) {
      textContent += part.text;
    }

    if (part.functionCall) {
      toolCalls.push({
        id: `call_${part.functionCall.name}_${Date.now()}_${toolCalls.length}`,
        type: "function",
        function: {
          name: part.functionCall.name,
          arguments: JSON.stringify(part.functionCall.args || {})
        }
      });
    }

    // Handle inline image data (from image generation models)
    const inlineData = part.inlineData || part.inline_data;
    if (inlineData?.data) {
      const mimeType = inlineData.mimeType || inlineData.mime_type || "image/png";
      textContent += `\n![image](data:${mimeType};base64,${inlineData.data})\n`;
    }
  }

  if (textContent) message.content = textContent;
  if (reasoningContent) message.reasoning_content = reasoningContent;
  if (toolCalls.length > 0) message.tool_calls = toolCalls;
  if (!message.content && !message.tool_calls) message.content = "";

  return { message, toolCalls };
}

/**
 * Convert Gemini usageMetadata → OpenAI usage.
 */
function convertUsage(geminiUsage) {
  if (!geminiUsage || typeof geminiUsage !== "object") return null;
  const result = {
    prompt_tokens: (geminiUsage.promptTokenCount || 0) + (geminiUsage.thoughtsTokenCount || 0),
    completion_tokens: geminiUsage.candidatesTokenCount || 0,
    total_tokens: geminiUsage.totalTokenCount || 0
  };
  if (geminiUsage.thoughtsTokenCount > 0) {
    result.completion_tokens_details = { reasoning_tokens: geminiUsage.thoughtsTokenCount };
  }
  if (geminiUsage.cachedContentTokenCount > 0) {
    result.prompt_tokens_details = { cached_tokens: geminiUsage.cachedContentTokenCount };
  }
  return result;
}

/**
 * Convert Gemini/Antigravity non-streaming body into OpenAI Chat Completions body.
 *
 * Handles both formats:
 *   - Wrapped: { response: { candidates: [...] } } (some Gemini proxy variants)
 *   - Unwrapped: { candidates: [...] } (raw Gemini API / Antigravity)
 *
 * @param {object} body - Gemini/Antigravity response body
 * @param {object} _state - Unused
 * @returns {object} OpenAI Chat Completions response body
 */
export function geminiToOpenAIBody(body, _state = null) {
  if (!body || typeof body !== "object") return body;

  // Pass through if already OpenAI Chat shape
  if (body.choices && Array.isArray(body.choices)) return body;

  // Unwrap if necessary
  const response = body.response || body;
  if (!response?.candidates?.[0]) return body;

  const candidate = response.candidates[0];
  const usage = response.usageMetadata || body.usageMetadata;
  const { message, toolCalls } = buildOpenAIMessageFromParts(candidate.content?.parts);

  // Use toOpenAIFinish concern with format="gemini" — handles STOP/MAX_TOKENS/SAFETY mapping
  let finishReason = toOpenAIFinish(candidate.finishReason, "gemini");
  // If tool calls present and finish was STOP, override to tool_calls
  if (toolCalls.length > 0 && finishReason === OPENAI_FINISH.STOP) {
    finishReason = OPENAI_FINISH.TOOL_CALLS;
  }

  const result = {
    id: `chatcmpl-${response.responseId || Date.now()}`,
    object: "chat.completion",
    created: Math.floor(new Date(response.createTime || Date.now()).getTime() / 1000),
    model: response.modelVersion || "gemini",
    choices: [{ index: 0, message, finish_reason: finishReason }]
  };

  const openaiUsage = convertUsage(usage);
  if (openaiUsage) result.usage = openaiUsage;

  return result;
}

// Register for all Gemini-family backend targets.
// Wire-level response shape is identical between Gemini, Gemini CLI, Antigravity,
// and Vertex — only the request-side wrappers differ.
register(FORMATS.GEMINI, FORMATS.OPENAI, null, geminiToOpenAIBody, { isBody: true });
register(FORMATS.GEMINI_CLI, FORMATS.OPENAI, null, geminiToOpenAIBody, { isBody: true });
register(FORMATS.ANTIGRAVITY, FORMATS.OPENAI, null, geminiToOpenAIBody, { isBody: true });
register(FORMATS.VERTEX, FORMATS.OPENAI, null, geminiToOpenAIBody, { isBody: true });