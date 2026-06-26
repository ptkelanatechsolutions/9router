import { register } from "../../index.js";
import { FORMATS } from "../../formats.js";
import { ROLE } from "../../schema/roles.js";

// Convert OpenAI Chat Completions non-streaming body → OpenAI Responses API body.
//
// OpenAI Responses API response shape (non-streaming):
//   {
//     id, object: "response",
//     created_at, model, status: "completed",
//     output: [
//       { type: "message", id, role: "assistant", status: "completed",
//         content: [{ type: "output_text", text, annotations: [] }]
//       },
//       { type: "function_call", id, call_id, name, arguments, status: "completed" }
//     ],
//     usage: { input_tokens, output_tokens, total_tokens }
//   }

// Reasoning content item type from the Responses API
const RESPONSES_REASONING = "reasoning";
const RESPONSES_OUTPUT_TEXT = "output_text";
const RESPONSES_MESSAGE = "message";
const RESPONSES_FUNCTION_CALL = "function_call";

/**
 * Build Responses API output[] from an OpenAI Chat message.
 */
function buildOutputItems(message) {
  const items = [];

  // Reasoning/thinking first (Responses API uses a separate reasoning item)
  if (message.reasoning_content && typeof message.reasoning_content === "string") {
    items.push({
      type: RESPONSES_REASONING,
      id: `rs_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
      summary: [{ type: "summary_text", text: message.reasoning_content }]
    });
  }

  // Text content → message item with output_text parts
  let textContent = "";
  if (typeof message.content === "string") {
    textContent = message.content;
  } else if (Array.isArray(message.content)) {
    for (const part of message.content) {
      if (typeof part === "string") {
        textContent += part;
      } else if (part?.type === "text" && typeof part.text === "string") {
        textContent += part.text;
      }
      // Image parts in Responses API use input_file or input_image, not output_text.
      // For body conversion, we lose them (same limitation as streaming).
    }
  }

  if (textContent.length > 0) {
    items.push({
      type: RESPONSES_MESSAGE,
      id: `msg_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
      role: ROLE.ASSISTANT,
      status: "completed",
      content: [{ type: RESPONSES_OUTPUT_TEXT, text: textContent, annotations: [] }]
    });
  }

  // Tool calls → function_call items (one per call)
  if (Array.isArray(message.tool_calls) && message.tool_calls.length > 0) {
    for (const tc of message.tool_calls) {
      items.push({
        type: RESPONSES_FUNCTION_CALL,
        id: tc.id || `fc_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
        call_id: tc.id || `call_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
        name: tc.function?.name || "",
        arguments: typeof tc.function?.arguments === "string"
          ? tc.function.arguments
          : JSON.stringify(tc.function?.arguments || {}),
        status: "completed"
      });
    }
  }

  // Responses API output can be empty in some edge cases, but most clients
  // expect at least one item. Fall back to an empty message if nothing else.
  if (items.length === 0) {
    items.push({
      type: RESPONSES_MESSAGE,
      id: `msg_${Date.now()}`,
      role: ROLE.ASSISTANT,
      status: "completed",
      content: [{ type: RESPONSES_OUTPUT_TEXT, text: "", annotations: [] }]
    });
  }

  return items;
}

/**
 * Convert OpenAI usage → Responses API usage.
 */
function convertUsage(openaiUsage) {
  if (!openaiUsage || typeof openaiUsage !== "object") {
    return { input_tokens: 0, output_tokens: 0, total_tokens: 0 };
  }
  return {
    input_tokens: openaiUsage.prompt_tokens || 0,
    output_tokens: openaiUsage.completion_tokens || 0,
    total_tokens: openaiUsage.total_tokens || 0
  };
}

/**
 * Convert OpenAI Chat Completions non-streaming body into OpenAI Responses API body.
 *
 * @param {object} body - OpenAI Chat Completions response body
 * @param {object} _state - Unused (kept for API parity)
 * @returns {object} OpenAI Responses API response body
 */
export function openaiChatToResponsesBody(body, _state = null) {
  if (!body || typeof body !== "object") return body;

  // Pass through if already Responses-shaped
  if (body.object === "response" && Array.isArray(body.output)) {
    return body;
  }

  const choice = body.choices?.[0];
  if (!choice) {
    return {
      id: body.id || `resp_${Date.now()}`,
      object: "response",
      created_at: body.created || Math.floor(Date.now() / 1000),
      model: body.model || "",
      status: "completed",
      output: [{
        type: RESPONSES_MESSAGE,
        id: `msg_${Date.now()}`,
        role: ROLE.ASSISTANT,
        status: "completed",
        content: [{ type: RESPONSES_OUTPUT_TEXT, text: "", annotations: [] }]
      }],
      usage: convertUsage(body.usage)
    };
  }

  const output = buildOutputItems(choice.message || {});

  return {
    id: body.id || `resp_${Date.now()}`,
    object: "response",
    created_at: body.created || Math.floor(Date.now() / 1000),
    model: body.model || "",
    status: "completed",
    output,
    usage: convertUsage(body.usage)
  };
}

// Register translator — invoked when source is OpenAI Chat and client target is Responses.
register(FORMATS.OPENAI, FORMATS.OPENAI_RESPONSES, null, openaiChatToResponsesBody, { isBody: true });