// Side-effect imports — each module calls register() at load to populate
// the responseRegistry with body-level translators for non-streaming responses.
//
// This mirrors the existing pattern at the bottom of translator/index.js for
// chunk-level translators (openai-to-claude.js, etc.).
//
// Body translators handle the full response body (Response.json() result),
// unlike chunk translators which handle individual SSE chunks during streaming.

// Backend → OpenAI Chat (target is OpenAI Chat Completions client)
import "./claude-to-openai-body.js";
import "./gemini-to-openai-body.js";
import "../ollama-to-openai.js";  // body translator is registered inline

// OpenAI Chat → Client (source is OpenAI Chat, client target varies)
import "./openai-chat-to-claude.js";
import "./openai-chat-to-gemini.js";
import "./openai-chat-to-responses.js";