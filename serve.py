#!/usr/bin/env python3
"""
serve.py - Standalone Zero-PyTorch OpenAI-Compatible Server for Google Gemma-4-26B-A4B-it (EXL3 3.50bpw)
           + Official oneiron-dev DFlash-2 EXL3 Drafter
Supports:
  - GET  /health, /v1/models
  - POST /tokenize, /v1/tokenize
  - POST /v1/chat/completions (streaming SSE & non-streaming, Gemma-4 <|channel>thought<channel|>
    reasoning_content, native Gemma-4 <|tool_call>call:fn{...}<tool_call|> tool calling,
    DFlash-2 speculative decoding & on-GPU Softcap+Top-64/Top-P/Temp Chain-8 sampler)
  - POST /v1/completions
Works on BOTH native Linux/WSL2 NVIDIA GPUs (`--backend cuda`) AND macOS USB4 (`--backend usb`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from run_gemma4 import Gemma4Engine, default_dflash_dir, default_model_dir

QUOTE = '<|"|>'
RE_THOUGHT = re.compile(r"<\|channel>thought\n?(.*?)<channel\|>", re.DOTALL)
RE_TOOL_CALL = re.compile(r"<\|tool_call>call:([A-Za-z0-9_.\-]+)\{(.*?)\}<tool_call\|>", re.DOTALL)


def _g4_str(s: str) -> str:
  return f"{QUOTE}{s}{QUOTE}"


def _format_g4_arg(val, escape_keys: bool = True) -> str:
  if val is None:
    return "null"
  if isinstance(val, bool):
    return "true" if val else "false"
  if isinstance(val, (int, float)):
    return str(val)
  if isinstance(val, str):
    return _g4_str(val)
  if isinstance(val, dict):
    parts = []
    for k in sorted(val.keys()):
      kk = _g4_str(str(k)) if escape_keys else str(k)
      parts.append(f"{kk}:{_format_g4_arg(val[k], escape_keys=escape_keys)}")
    return "{" + ",".join(parts) + "}"
  if isinstance(val, (list, tuple)):
    return "[" + ",".join(_format_g4_arg(x, escape_keys=escape_keys) for x in val) + "]"
  return _g4_str(str(val))


def _format_g4_params(props: dict) -> str:
  items = []
  for k in sorted(props.keys()):
    v = props[k]
    if not isinstance(v, dict):
      continue
    fields = []
    if v.get("description"):
      fields.append(f"description:{_g4_str(str(v['description']))}")
    t = str(v.get("type", "string")).upper()
    if t == "ARRAY" and isinstance(v.get("items"), dict):
      it = v["items"]
      sub = []
      if it.get("description"):
        sub.append(f"description:{_g4_str(str(it['description']))}")
      if it.get("properties"):
        sub.append(f"properties:{{{_format_g4_params(it['properties'])}}}")
      if it.get("required"):
        sub.append("required:[" + ",".join(_g4_str(str(r)) for r in it["required"]) + "]")
      if it.get("type"):
        sub.append(f"type:{_g4_str(str(it['type']).upper())}")
      fields.append("items:{" + ",".join(sub) + "}")
    elif t == "OBJECT" and v.get("properties"):
      fields.append(f"properties:{{{_format_g4_params(v['properties'])}}}")
      if v.get("required"):
        fields.append("required:[" + ",".join(_g4_str(str(r)) for r in v["required"]) + "]")
    elif v.get("enum"):
      fields.append("enum:[" + ",".join(_g4_str(str(e)) for e in v["enum"]) + "]")
    fields.append(f"type:{_g4_str(t)}")
    items.append(f"{k}:{{{','.join(fields)}}}")
  return ",".join(items)


def _format_g4_tool_decl(tool: dict) -> str:
  fn = tool.get("function", tool)
  name = fn.get("name", "")
  desc = fn.get("description", "")
  parts = [f"description:{_g4_str(str(desc))}"]
  params = fn.get("parameters")
  if isinstance(params, dict) and (params.get("properties") or params.get("type")):
    pfields = []
    if params.get("properties"):
      pfields.append(f"properties:{{{_format_g4_params(params['properties'])}}}")
    if params.get("required"):
      pfields.append("required:[" + ",".join(_g4_str(str(r)) for r in params["required"]) + "]")
    if params.get("type"):
      pfields.append(f"type:{_g4_str(str(params['type']).upper())}")
    parts.append("parameters:{" + ",".join(pfields) + "}")
  return f"declaration:{name}{{{','.join(parts)}}}"


def _extract_text(content) -> str:
  if content is None:
    return ""
  if isinstance(content, str):
    return content
  if isinstance(content, list):
    out = []
    for p in content:
      if isinstance(p, str):
        out.append(p)
      elif isinstance(p, dict) and p.get("type") == "text":
        out.append(str(p.get("text") or ""))
    return "".join(out)
  return json.dumps(content, ensure_ascii=False)


def build_gemma4_prompt(
  messages: list[dict],
  tools: list[dict] | None = None,
  enable_thinking: bool = True,
) -> tuple[str, bool]:
  """
  Matches google/gemma-4-26B-A4B-it official chat_template.jinja verbatim.
  Returns (prompt_text, expects_thought_channel).
  """
  msgs = list(messages or [])
  out = ["<bos>"]
  has_sys = bool(msgs and msgs[0].get("role") in ("system", "developer"))

  if enable_thinking or tools or has_sys:
    out.append("<|turn>system\n")
    if enable_thinking:
      out.append("<|think|>\n")
    if has_sys:
      out.append(_extract_text(msgs[0].get("content")).strip())
      msgs = msgs[1:]
    if tools:
      for t in tools:
        out.append("<|tool>" + _format_g4_tool_decl(t).strip() + "<tool|>")
    out.append("<turn|>\n")

  last_user_idx = -1
  for i, m in enumerate(msgs):
    if m.get("role") == "user":
      last_user_idx = i

  prev_type = None
  prev_non_tool_role = None
  for i, m in enumerate(msgs):
    role_raw = m.get("role", "user")
    if role_raw == "tool":
      continue
    prev_type = None
    role = "model" if role_raw == "assistant" else role_raw
    cont = (role == "model" and prev_non_tool_role == "assistant")
    if not cont:
      out.append(f"<|turn>{role}\n")

    if role == "model":
      think_txt = m.get("reasoning_content") or m.get("reasoning") or m.get("thinking") or ""
      if isinstance(think_txt, str) and think_txt and (i > last_user_idx):
        out.append(f"<|channel>thought\n{think_txt}\n<channel|>")

    tcs = m.get("tool_calls") or []
    if tcs:
      for tc in tcs:
        fn = tc.get("function", tc)
        fname = fn.get("name", "")
        fargs = fn.get("arguments", {})
        if isinstance(fargs, str):
          try:
            fargs = json.loads(fargs) if fargs.strip() else {}
          except Exception:
            fargs = {}
        inner = ""
        if isinstance(fargs, dict):
          inner = ",".join(f"{k}:{_format_g4_arg(fargs[k], escape_keys=False)}" for k in sorted(fargs.keys()))
        out.append(f"<|tool_call>call:{fname}{{{inner}}}<tool_call|>")
      prev_type = "tool_call"

    # Forward-scan consecutive role:tool responses
    tr_out = False
    if tcs:
      for k in range(i + 1, len(msgs)):
        if msgs[k].get("role") != "tool":
          break
        follow = msgs[k]
        tname = follow.get("name") or "unknown"
        tcid = follow.get("tool_call_id")
        if tcid:
          for tc in tcs:
            if tc.get("id") == tcid:
              tname = tc.get("function", tc).get("name", tname)
        tbody = _extract_text(follow.get("content"))
        try:
          parsed = json.loads(tbody)
        except Exception:
          parsed = tbody
        if isinstance(parsed, dict):
          rinner = ",".join(f"{rk}:{_format_g4_arg(parsed[rk], escape_keys=False)}" for rk in sorted(parsed.keys()))
          out.append(f"<|tool_response>response:{tname}{{{rinner}}}<tool_response|>")
        else:
          out.append(f"<|tool_response>response:{tname}{{value:{_format_g4_arg(parsed, escape_keys=False)}}}<tool_response|>")
        tr_out = True
        prev_type = "tool_response"

    content = _extract_text(m.get("content"))
    if role == "model":
      content = RE_THOUGHT.sub("", content).strip()
    else:
      content = content.strip()
    out.append(content)

    # Check next non-tool role
    next_nt = None
    for j in range(i + 1, len(msgs)):
      if msgs[j].get("role") != "tool":
        next_nt = msgs[j].get("role")
        break
    if prev_type == "tool_call" and not tr_out:
      out.append("<|tool_response>")
    elif role == "model" and next_nt == "assistant" and (not tcs or tr_out):
      pass
    elif not (tr_out and not content and next_nt is None):
      out.append("<turn|>\n")
    prev_non_tool_role = role_raw

  if prev_type not in ("tool_response", "tool_call"):
    out.append("<|turn>model\n")
    if not enable_thinking:
      out.append("<|channel>thought\n<channel|>")
      return "".join(out), False
    return "".join(out), True
  if prev_type == "tool_response" and enable_thinking:
    out.append("<|channel>thought\n")
    return "".join(out), True
  return "".join(out), False


def _parse_g4_obj(raw: str) -> dict:
  """Recursive-descent parser for Gemma-4 tool-call arg syntax: k:<|"|>v<|"|>,n:42,b:true,a:[...]"""
  s = raw.strip()
  if not s:
    return {}
  n = len(s)
  pos = 0

  def skip_ws():
    nonlocal pos
    while pos < n and s[pos] in " \t\r\n":
      pos += 1

  def parse_str() -> str:
    nonlocal pos
    if s.startswith(QUOTE, pos):
      pos += len(QUOTE)
      end = s.find(QUOTE, pos)
      if end < 0:
        res = s[pos:]
        pos = n
        return res
      res = s[pos:end]
      pos = end + len(QUOTE)
      return res
    if pos < n and s[pos] == '"':
      pos += 1
      chars = []
      while pos < n and s[pos] != '"':
        if s[pos] == "\\" and pos + 1 < n:
          pos += 1
        chars.append(s[pos])
        pos += 1
      if pos < n:
        pos += 1
      return "".join(chars)
    # Bare word / identifier
    start = pos
    while pos < n and s[pos] not in ",}]: \t\r\n":
      pos += 1
    return s[start:pos]

  def parse_val():
    nonlocal pos
    skip_ws()
    if pos >= n:
      return None
    if s.startswith(QUOTE, pos) or s[pos] == '"':
      return parse_str()
    if s[pos] == "{":
      pos += 1
      obj = {}
      while True:
        skip_ws()
        if pos >= n or s[pos] == "}":
          if pos < n:
            pos += 1
          break
        k = parse_str()
        skip_ws()
        if pos < n and s[pos] == ":":
          pos += 1
        obj[k] = parse_val()
        skip_ws()
        if pos < n and s[pos] == ",":
          pos += 1
      return obj
    if s[pos] == "[":
      pos += 1
      arr = []
      while True:
        skip_ws()
        if pos >= n or s[pos] == "]":
          if pos < n:
            pos += 1
          break
        arr.append(parse_val())
        skip_ws()
        if pos < n and s[pos] == ",":
          pos += 1
      return arr
    tok = parse_str()
    if tok == "true":
      return True
    if tok == "false":
      return False
    if tok == "null":
      return None
    try:
      return int(tok)
    except ValueError:
      try:
        return float(tok)
      except ValueError:
        return tok

  try:
    res = parse_val() if s.startswith("{") else None
    if isinstance(res, dict):
      return res
    # Top-level key:val pairs without outer braces
    pos = 0
    obj = {}
    while True:
      skip_ws()
      if pos >= n:
        break
      k = parse_str()
      skip_ws()
      if pos < n and s[pos] == ":":
        pos += 1
      obj[k] = parse_val()
      skip_ws()
      if pos < n and s[pos] == ",":
        pos += 1
    return obj
  except Exception:
    try:
      return json.loads("{" + s.replace(QUOTE, '"') + "}")
    except Exception:
      return {"raw": s}


def split_gemma4_output(raw_text: str, started_in_thought: bool = False) -> tuple[str, str, list[dict]]:
  thoughts: list[str] = []
  text = raw_text
  if started_in_thought and not text.startswith("<|channel>thought"):
    if "<channel|>" in text:
      th, text = text.split("<channel|>", 1)
      thoughts.append(th.strip())
    else:
      return text.strip(), "", []

  def _cap_thought(m):
    t = m.group(1).strip()
    if t:
      thoughts.append(t)
    return ""

  text = RE_THOUGHT.sub(_cap_thought, text)
  # Unclosed <|channel>thought (truncated by max_tokens)
  if "<|channel>thought" in text:
    pre, rest = text.split("<|channel>thought", 1)
    thoughts.append(rest.strip())
    text = pre

  tool_calls: list[dict] = []
  def _cap_tool(m):
    fname = m.group(1).strip()
    args = _parse_g4_obj(m.group(2))
    tool_calls.append({
      "id": f"call_{uuid.uuid4().hex[:12]}",
      "type": "function",
      "function": {"name": fname, "arguments": json.dumps(args, ensure_ascii=False)},
    })
    return ""

  body = RE_TOOL_CALL.sub(_cap_tool, text)
  # Strip stray special tokens
  for tok_s in ("<turn|>", "<eos>", "<bos>", "<|channel>", "<channel|>"):
    body = body.replace(tok_s, "")
  return "\n".join(t for t in thoughts if t).strip(), body.strip(), tool_calls


def make_handler(engine: Gemma4Engine, lock: threading.Lock, model_id: str):
  tok = engine.tok

  class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
      sys.stderr.write(f"[serve] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, code: int, obj: dict):
      raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
      self.send_response(code)
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(raw)))
      self.send_header("Access-Control-Allow-Origin", "*")
      self.end_headers()
      self.wfile.write(raw)

    def _send_sse_headers(self):
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream; charset=utf-8")
      self.send_header("Cache-Control", "no-cache")
      self.send_header("Connection", "close")
      self.send_header("Access-Control-Allow-Origin", "*")
      self.end_headers()

    def _sse(self, obj: dict | str):
      payload = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
      self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
      self.wfile.flush()

    def do_OPTIONS(self):
      self.send_response(204)
      self.send_header("Access-Control-Allow-Origin", "*")
      self.send_header("Access-Control-Allow-Headers", "*")
      self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
      self.end_headers()

    def do_GET(self):
      path = self.path.split("?", 1)[0]
      if path in ("/health", "/healthz", "/v1/health"):
        self._send_json(200, {
          "status": "ok",
          "model": model_id,
          "max_ctx": engine.max_ctx,
          "spec_mode": engine.spec_mode,
          "df2_block": engine.df2_block,
          "backend": engine.backend_name,
        })
      elif path in ("/v1/models", "/models"):
        self._send_json(200, {
          "object": "list",
          "data": [{
            "id": model_id,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "google",
            "max_model_len": engine.max_ctx,
          }],
        })
      else:
        self._send_json(404, {"error": f"Unknown path {self.path}"})

    def do_POST(self):
      try:
        clen = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(clen).decode("utf-8")) if clen > 0 else {}
      except Exception as e:
        self._send_json(400, {"error": f"Invalid JSON: {e}"})
        return

      path = self.path.split("?", 1)[0]
      if path in ("/tokenize", "/v1/tokenize", "/v1/token/encode"):
        text = body.get("text")
        if text is None:
          text = body.get("prompt")
        if text is None:
          text = body.get("content", "")
        if not isinstance(text, str):
          self._send_json(400, {"error": "text/prompt/content must be a string"})
          return
        enc = tok.encode(text, add_special_tokens=False)
        ids = enc.ids if hasattr(enc, "ids") else list(enc)
        self._send_json(200, {"tokens": ids, "count": len(ids), "length": len(ids)})
        return

      if path in ("/v1/chat/completions", "/chat/completions"):
        self._handle_chat(body)
      elif path in ("/v1/completions", "/completions"):
        self._handle_completions(body)
      else:
        self._send_json(404, {"error": f"Unknown path {self.path}"})

    def _handle_chat(self, body: dict):
      messages = body.get("messages") or []
      tools = body.get("tools")
      max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096)
      temperature = float(body.get("temperature", 0.0))
      top_p = float(body.get("top_p", 0.95))
      top_k = int(body.get("top_k", 64))
      rep_pen = float(body.get("repetition_penalty", 1.0))
      stream = bool(body.get("stream", False))
      chat_kwargs = body.get("chat_template_kwargs") or {}
      enable_thinking = bool(chat_kwargs.get("enable_thinking", body.get("enable_thinking", True)))
      if str(body.get("reasoning_effort", "")).lower() == "none":
        enable_thinking = False
      stop_seqs = body.get("stop") or []
      if isinstance(stop_seqs, str):
        stop_seqs = [stop_seqs]

      prompt_str, expects_thought = build_gemma4_prompt(messages, tools=tools, enable_thinking=enable_thinking)
      started_in_thought = prompt_str.endswith("<|channel>thought\n")
      prompt_ids = tok.encode(prompt_str, add_special_tokens=False).ids
      if len(prompt_ids) >= engine.max_ctx - 16:
        self._send_json(400, {"error": f"Prompt too long: {len(prompt_ids)} >= {engine.max_ctx}"})
        return

      req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
      created = int(time.time())
      stats: dict = {}

      if not stream:
        with lock:
          gen_ids = []
          for tid in engine.generate_stream(
            prompt_ids, max_tokens=max_tokens, temperature=temperature,
            top_k=top_k, top_p=top_p, repetition_penalty=rep_pen, stats_out=stats,
          ):
            if tid in engine.eos_ids:
              break
            gen_ids.append(tid)
        raw_text = tok.decode(gen_ids, skip_special_tokens=False)
        for sseq in stop_seqs:
          if sseq and sseq in raw_text:
            raw_text = raw_text.split(sseq, 1)[0]
        reasoning, content, tool_calls = split_gemma4_output(raw_text, started_in_thought=started_in_thought)
        finish_reason = "tool_calls" if tool_calls else ("length" if len(gen_ids) >= max_tokens else "stop")
        msg: dict = {"role": "assistant", "content": content if (content or not tool_calls) else None}
        if reasoning:
          msg["reasoning_content"] = reasoning
        if tool_calls:
          msg["tool_calls"] = tool_calls
        self._send_json(200, {
          "id": req_id,
          "object": "chat.completion",
          "created": created,
          "model": model_id,
          "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
          "usage": {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(gen_ids),
            "total_tokens": len(prompt_ids) + len(gen_ids),
          },
          "timings": {
            "prefill_tok_s": round(stats.get("pf_tps", 0.0), 1),
            "decode_tok_s": round(stats.get("dec_tps", 0.0), 1),
            "avg_accept_len": round(stats.get("avg_al", 1.0), 2),
          },
        })
        return

      # Streaming SSE path (O(1) incremental decoder + Gemma-4 channel/tool state machine)
      self._send_sse_headers()
      self._sse({
        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
      })
      gen_ids: list[int] = []
      pending_ids: list[int] = []
      in_thought = started_in_thought
      in_tool = False
      tool_buf = ""
      tool_calls: list[dict] = []
      buf = ""
      tail_text = ""
      hit_stop = False

      def emit_delta(field: str, txt: str):
        if not txt:
          return
        self._sse({
          "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
          "choices": [{"index": 0, "delta": {field: txt}, "finish_reason": None}],
        })

      with lock:
        for tid in engine.generate_stream(
          prompt_ids, max_tokens=max_tokens, temperature=temperature,
          top_k=top_k, top_p=top_p, repetition_penalty=rep_pen, stats_out=stats,
        ):
          if tid in engine.eos_ids:
            break
          gen_ids.append(tid)
          pending_ids.append(tid)
          decoded = tok.decode(pending_ids, skip_special_tokens=False)
          if "\ufffd" in decoded and len(pending_ids) < 6:
            continue
          piece = decoded
          pending_ids.clear()
          if not piece:
            continue

          if stop_seqs:
            tail_text = (tail_text + piece)[-128:]
            for sseq in stop_seqs:
              if sseq and sseq in tail_text:
                hit_stop = True
                break
            if hit_stop:
              break

          buf += piece
          while buf:
            if in_tool:
              end_i = buf.find("<tool_call|>")
              if end_i < 0:
                tool_buf += buf
                buf = ""
              else:
                tool_buf += buf[:end_i]
                buf = buf[end_i + len("<tool_call|>"):]
                m = re.match(r"call:([A-Za-z0-9_.\-]+)\{(.*)\}$", tool_buf.strip(), re.DOTALL)
                if m:
                  tc = {
                    "index": len(tool_calls),
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                      "name": m.group(1).strip(),
                      "arguments": json.dumps(_parse_g4_obj(m.group(2)), ensure_ascii=False),
                    },
                  }
                  tool_calls.append(tc)
                  self._sse({
                    "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                    "choices": [{"index": 0, "delta": {"tool_calls": [tc]}, "finish_reason": None}],
                  })
                tool_buf = ""
                in_tool = False
            elif in_thought:
              end_i = buf.find("<channel|>")
              if end_i >= 0:
                emit_delta("reasoning_content", buf[:end_i])
                buf = buf[end_i + len("<channel|>"):]
                in_thought = False
              else:
                # Keep small suffix in case '<channel|>' splits across chunks
                keep = 12 if "<" in buf[-12:] else 0
                if keep < len(buf):
                  emit_delta("reasoning_content", buf[:len(buf) - keep])
                  buf = buf[len(buf) - keep:]
                break
            else:
              i_th = buf.find("<|channel>thought")
              i_tc = buf.find("<|tool_call>")
              if i_th >= 0 and (i_tc < 0 or i_th < i_tc):
                if i_th > 0:
                  emit_delta("content", buf[:i_th])
                buf = buf[i_th + len("<|channel>thought"):]
                if buf.startswith("\n"):
                  buf = buf[1:]
                in_thought = True
              elif i_tc >= 0:
                if i_tc > 0:
                  emit_delta("content", buf[:i_tc])
                buf = buf[i_tc + len("<|tool_call>"):]
                in_tool = True
                tool_buf = ""
              else:
                keep = 18 if "<" in buf[-18:] else 0
                if keep < len(buf):
                  emit_delta("content", buf[:len(buf) - keep])
                  buf = buf[len(buf) - keep:]
                break

      if buf and not in_tool:
        emit_delta("reasoning_content" if in_thought else "content", buf)

      finish_reason = "tool_calls" if tool_calls else ("length" if len(gen_ids) >= max_tokens else "stop")
      self._sse({
        "id": req_id, "object": "chat.completion.chunk", "created": created, "model": model_id,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        "usage": {
          "prompt_tokens": len(prompt_ids),
          "completion_tokens": len(gen_ids),
          "total_tokens": len(prompt_ids) + len(gen_ids),
        },
      })
      self._sse("[DONE]")

    def _handle_completions(self, body: dict):
      prompt = body.get("prompt", "")
      if isinstance(prompt, list):
        prompt = prompt[0] if prompt else ""
      max_tokens = int(body.get("max_tokens") or 256)
      temperature = float(body.get("temperature", 0.0))
      top_p = float(body.get("top_p", 0.95))
      top_k = int(body.get("top_k", 64))
      rep_pen = float(body.get("repetition_penalty", 1.0))
      prompt_ids = [engine.bos_id] + tok.encode(str(prompt), add_special_tokens=False).ids
      stats: dict = {}
      with lock:
        gen_ids = []
        for tid in engine.generate_stream(
          prompt_ids, max_tokens=max_tokens, temperature=temperature,
          top_k=top_k, top_p=top_p, repetition_penalty=rep_pen, stats_out=stats,
        ):
          if tid in engine.eos_ids:
            break
          gen_ids.append(tid)
      text = tok.decode(gen_ids, skip_special_tokens=True)
      self._send_json(200, {
        "id": f"cmpl-{uuid.uuid4().hex[:16]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [{"text": text, "index": 0, "finish_reason": "length" if len(gen_ids) >= max_tokens else "stop"}],
        "usage": {
          "prompt_tokens": len(prompt_ids),
          "completion_tokens": len(gen_ids),
          "total_tokens": len(prompt_ids) + len(gen_ids),
        },
      })

  return Handler


def main():
  ap = argparse.ArgumentParser(description="Gemma-4-26B-A4B + DFlash-2 OpenAI Server")
  ap.add_argument("--model-dir", type=str, default=str(default_model_dir()))
  ap.add_argument("--dflash-dir", type=str, default=str(default_dflash_dir()))
  ap.add_argument("--model-id", type=str, default="gemma-4-26b-a4b")
  ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "usb"])
  ap.add_argument("--device", type=int, default=0)
  ap.add_argument("--max-ctx", type=int, default=262144)
  ap.add_argument("--prefill-chunk", type=int, default=128)
  ap.add_argument("--spec", default="dflash2", choices=["dflash2", "chain", "off"])
  ap.add_argument("--df2-block", type=int, default=6)
  ap.add_argument("--tap-mode", type=int, default=2)
  ap.add_argument("--df2-chain", type=int, default=3)
  ap.add_argument("--chain-steps", type=int, default=8)
  ap.add_argument("--swa-splits", type=int, default=4)
  ap.add_argument("--full-splits", type=int, default=8)
  ap.add_argument("--host", default="127.0.0.1")
  ap.add_argument("--port", type=int, default=8080)
  args = ap.parse_args()

  eng = Gemma4Engine(
    model_dir=args.model_dir,
    dflash_dir=args.dflash_dir,
    max_ctx=args.max_ctx,
    prefill_chunk=args.prefill_chunk,
    spec_mode=args.spec,
    df2_block=args.df2_block,
    df2_tap_mode=args.tap_mode,
    df2_chain=args.df2_chain,
    chain_steps=args.chain_steps,
    swa_splits=args.swa_splits,
    full_splits=args.full_splits,
    backend=args.backend,
    device_id=args.device,
  )
  lock = threading.Lock()
  srv = ThreadingHTTPServer((args.host, args.port), make_handler(eng, lock, args.model_id))
  print(f"[Gemma-4-26B-A4B] Listening on http://{args.host}:{args.port}/v1 (model={args.model_id})", flush=True)
  srv.serve_forever()


if __name__ == "__main__":
  main()
