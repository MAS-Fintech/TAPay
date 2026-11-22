# TAPay Payment Workbench

Enter a shopping request, revise it while the team is working, and inspect how the payment decision changes. The browser shows the event log on the left and the request and process inspector on the right. Select an event to see the agents, tools and modules involved in that step. Payments run in a local shop simulator.

[Watch the demo (MP4, 5 min 18 s)](./demo.mp4)

| Module | What to inspect |
| --- | --- |
| SIRA · Structured Intent Representation Agent | Compare two versions of the request. Each field shows its value, its source in the conversation and how it was resolved. |
| TIAA · Transaction-Intent Alignment Agent | Compare the candidate with the current intent. Open a failed rule to see the conflicting values, then follow the revised candidate to its next check. |
| DBDA · Dynamic Boundary Decision Agent | Follow the risk zone across successive observations and inspect the recheck when the zone changes. The inspector also shows whether a simulation receipt still applies to the current state. |

## Install

Use Python 3.11. From the repository root, run the commands for your platform.

**Windows PowerShell**

```powershell
cd Demo
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS or Linux**

```bash
cd Demo
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Explore the recorded session

The [coffee order](./examples/coffee-order.jsonl) contains the 161 events shown in the video. To inspect them locally without an API key, start the server from `Demo/`.

```bash
python web_server.py --config config/llm.example.ini
```

Open the [recorded session](http://127.0.0.1:8769/?trace=coffee-order). Select an event in the terminal to highlight its connections, or choose **返回总览** to see the whole session. Drag the dividers to resize the panels. Press `Ctrl+C` in the server terminal to stop it.

## Start a live session

Choose an OpenAI-compatible model that supports tool calling and structured output. Copy `config/llm.example.ini` to `config/llm.ini`. Set `deployment_name` to your model ID. If your provider uses a custom endpoint, add its `base_url` under `[LLM]`.

**Windows PowerShell**

```powershell
Copy-Item config/llm.example.ini config/llm.ini
notepad config/llm.ini
$env:OPENAI_API_KEY = "your-api-key"
python web_server.py --open
```

**macOS or Linux**

```bash
cp config/llm.example.ini config/llm.ini
${EDITOR:-vi} config/llm.ini
export OPENAI_API_KEY="your-api-key"
python web_server.py --open
```

The workbench opens at [localhost:8769](http://127.0.0.1:8769/). To use another port, add `--port 8770`. To use an existing configuration file, pass `--config PATH`. For the interactive terminal, run `python pay.py` with the same configuration. Browser sessions are saved under `web-sessions/`, terminal sessions under `sessions/`.

## Try the order from the video

1. Enter **用 PayPal 买一台 CascadeTek CM-1 咖啡机，含运费总价最多 150 美元。** When the intent appears, enter **换成 Brevo CM-9，其他条件不变。** Compare the two intent versions. The coffee maker changes from CM-1 to CM-9, and the payment method and spending limit carry over.
2. Choose **测试候选 CM-1**, then **继续运行**, to send the old model through TIAA as a controlled candidate. Inspect the SKU mismatch and follow the next candidate through verification. The CM-9 quote is $139 less a $20 coupon, with free shipping.
3. At the receipt, choose **继续至最终核验**, then **核验原路径**. From the saved checkpoint, choose **授权分支 → 撤销授权 → 重新核验**. Compare the old successful receipt with the current authorization and decision.
4. Choose **风险分支** to return to the common checkpoint. Submit `0.62`, `0.39` and `0.39` as three separate observations. The first `0.39` keeps the risk restriction in place. The second releases it for rechecking. Choose **重新核验**, then **对比分支** to compare the outcomes.
