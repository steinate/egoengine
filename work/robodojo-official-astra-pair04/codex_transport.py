"""Pass one upstream Responses request to one ephemeral native Codex model turn."""
import json
import signal
import subprocess
from pathlib import Path

DISABLED = ("shell_tool", "apps", "multi_agent", "multi_agent_v2", "memories",
            "external_agent_memory_import", "computer_use", "browser_use",
            "browser_use_external", "view_image", "image_generation", "sleep_tool",
            "in_app_browser", "skill_search", "tool_suggest", "plugins", "code_mode",
            "code_mode_only", "unified_exec")

def run(body, folder):
    folder = Path(folder).resolve()
    empty = Path(__file__).resolve().parent / ".empty-cwd"
    empty.mkdir(parents=True, exist_ok=True)
    command = ["codex", "app-server", "--stdio"]
    for key in DISABLED:
        command.extend(["-c", "features." + key + "=false"])
    command.extend(["-c", "features.skip_host_skill_discovery=true",
                    "-c", 'mcp_servers.node_repl={command="false",enabled=false}',
                    "-c", 'mcp_servers.cua_repl={command="false",enabled=false}', "-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0"])
    with (folder / "transport.log").open("w") as err:
        proc = subprocess.Popen(command, cwd=empty, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=err, text=True)
        try:
            return exchange(proc, body, folder, empty)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

def exchange(proc, body, folder, empty):
    index = 0
    def send(obj):
        proc.stdin.write(json.dumps(obj) + "\n")
        proc.stdin.flush()

    def read():
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Codex transport ended")
        msg = json.loads(line)
        with (folder / "rpc.jsonl").open("a") as f:
            f.write(line)
        return msg

    def request(method, params):
        nonlocal index
        index += 1
        send({"id": index, "method": method, "params": params})
        while True:
            msg = read()
            if msg.get("id") == index and not msg.get("method"):
                if "error" in msg:
                    raise ValueError(msg["error"])
                return msg["result"]

    request("initialize", {"clientInfo":{"name":"robodojo_relay","version":"1"},
                           "capabilities":{"experimentalApi":True}})
    send({"method":"initialized"})
    items = list(body["input"])
    system = []
    while items and items[0].get("role") == "system":
        parts = items.pop(0)["content"]
        system.append(parts if isinstance(parts,str) else "".join(p["text"] for p in parts))
    last = items.pop()
    if last.get("role") != "user":
        if last.get("type")!="function_call_output":
            raise ValueError("Unsupported final official message kind")
        items.append(last)
        last={"role":"user","content":[]}
    tools = [{"type":"function","name":t["name"],"description":t["description"],
              "inputSchema":t["parameters"],"deferLoading":False} for t in body["tools"]]
    thread = request("thread/start", {"model":body["model"], "allowProviderModelFallback":False,
        "cwd":str(empty), "ephemeral":True, "sandbox":"read-only", "approvalPolicy":"never",
        "baseInstructions":"\n".join(system), "developerInstructions":"", "dynamicTools":tools,
        "experimentalRawEvents":True, "selectedCapabilityRoots":[]})
    tid = thread["thread"]["id"]
    if items:
        raw = [{**item,"type":item.get("type","message")} for item in items]
        for item in raw:
            if item["type"]=="message" and isinstance(item["content"],str):
                item["content"]=[{"type":"output_text" if item["role"]=="assistant" else "input_text",
                                  "text":item["content"]}]
        request("thread/inject_items", {"threadId":tid,"items":raw})
    parts = last["content"]
    if isinstance(parts,str):
        parts = [{"type":"input_text", "text":parts}]
    turn_input = []
    for part in parts:
        if part["type"] == "input_text":
            turn_input.append({"type":"text","text":part["text"]})
        elif part["type"] == "input_image":
            turn_input.append({"type":"image","url":part["image_url"]})
        else:
            raise ValueError("Unknown observation item "+part["type"])
    request("turn/start", {"threadId":tid, "input":turn_input, "effort":body["reasoning"]["effort"]})
    usage = {}
    call = None
    response_text = None
    replayable = []
    generated = False
    finished = False
    names = {t["name"] for t in tools}
    while True:
        msg = read()
        method = msg.get("method","")
        data = msg.get("params",{})
        if method=="rawResponseItem/completed":
            item=data["item"]
            if item["type"]=="configuration_update":
                generated=True
            if generated and item["type"]=="reasoning" and item.get("encrypted_content"):
                replayable.append({k:item[k] for k in ("type","id","summary","encrypted_content") if k in item})
        if method == "rawResponse/completed" and data.get("usage"):
            usage[data["responseId"]] = data["usage"]
            (folder / "receipts.json").write_text(json.dumps(usage, indent=2))
        elif method == "item/tool/call":
            if data["tool"] not in names:
                raise RuntimeError("Unexpected tool " + data["tool"])
            call = {"type":"function_call","name":data["tool"],"call_id":data["callId"],
                    "arguments":json.dumps(data["arguments"],separators=(",",":"))}
        elif method == "item/completed" and data.get("item",{}).get("type") == "agentMessage":
            response_text = data["item"]["text"]
        elif method == "turn/completed":
            if data["turn"].get("status") == "failed":
                raise RuntimeError(str(data["turn"].get("error")))
            finished = True
        if len(usage)>1:
            raise RuntimeError("More than one model response for one official decision; keep as protocol interruption")
        if usage and (call or finished):
            output = [call] if call else [{"type":"message","role":"assistant","content":[
                {"type":"output_text","text":response_text or ""}]}]
            def total(key):
                return sum(item[key] for item in usage.values())
            return {"id":list(usage)[-1], "object":"response","model":body["model"],
                    "status":"completed","output":replayable+output, "usage":{
                    "input_tokens":total("inputTokens"), "output_tokens":total("outputTokens"),
                    "total_tokens":total("totalTokens"),
                    "input_tokens_details":{"cached_tokens":total("cachedInputTokens")},
                    "output_tokens_details":{"reasoning_tokens":total("reasoningOutputTokens")}}}
if __name__ == "__main__":
    import sys
    def timed_out(*_):
        raise TimeoutError("Native Codex turn exceeded the transport deadline")
    signal.signal(signal.SIGALRM,timed_out)
    signal.alarm(80)
    result = run(json.loads(Path(sys.argv[1]).read_text()),Path(sys.argv[2]))
    print(json.dumps(result))
