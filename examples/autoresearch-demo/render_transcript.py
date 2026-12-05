#!/usr/bin/env python3
"""render_transcript.py — 把 claude -p 的 stream-json transcript 渲染成可读 Markdown。

用法：
    python3 render_transcript.py agent-run/transcript.jsonl > agent-run/transcript.md
"""
from __future__ import annotations

import json
import sys


def shorten(s, n=500):
    s = s.strip()
    return s if len(s) <= n else s[:n] + f" …[+{len(s) - n} chars]"


def tool_use_line(name, inp):
    if name == "Bash":
        return f"**$** `{shorten(inp.get('command', ''), 220)}`"
    if name in ("Write", "Edit"):
        return f"**{name}** → `{inp.get('file_path', '')}`"
    if name == "Read":
        return f"**Read** ← `{inp.get('file_path', '')}`"
    if name == "Skill":
        return f"**Skill** ⚡ `{inp.get('skill', '')}`"
    if name in ("Glob", "Grep"):
        return f"**{name}** `{inp.get('pattern', '')}`"
    keys = ", ".join(f"{k}={shorten(str(v), 60)}" for k, v in list(inp.items())[:3])
    return f"**{name}**({keys})"


def main():
    src = open(sys.argv[1], encoding="utf-8") if len(sys.argv) > 1 else sys.stdin
    out = ["# Agent 飞行记录（claude -p stream-json 渲染）", ""]
    n_tool = n_text = 0
    for line in src:
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = ev.get("type")
        if t == "assistant":
            for blk in ev.get("message", {}).get("content", []):
                bt = blk.get("type")
                if bt == "text" and blk.get("text", "").strip():
                    n_text += 1
                    out.append(f"\n> 🤖 {shorten(blk['text'], 1500)}\n")
                elif bt == "tool_use":
                    n_tool += 1
                    out.append(f"\n{tool_use_line(blk.get('name', '?'), blk.get('input', {}))}\n")
        elif t == "user":
            for blk in ev.get("message", {}).get("content", []):
                if blk.get("type") == "tool_result":
                    c = blk.get("content")
                    if isinstance(c, list):
                        c = " ".join(x.get("text", "") for x in c
                                     if isinstance(x, dict))
                    if isinstance(c, str) and c.strip():
                        out.append(f"  \n  ```\n  {shorten(c, 400)}\n  ```")
        elif t == "result":
            out.append(f"\n---\n**最终结果**（{ev.get('num_turns', '?')} turns, "
                       f"{ev.get('duration_ms', 0) / 1000:.0f}s）:\n\n"
                       f"{shorten(str(ev.get('result', '')), 3000)}\n")
    out.append(f"\n---\n*统计：{n_text} 段叙述 / {n_tool} 次工具调用*\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
