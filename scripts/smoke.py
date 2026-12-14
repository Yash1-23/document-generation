from docgen import llm

for agent in llm.AGENT_MODELS:
    try:
        r = llm.get_chat("agent", agent).invoke("Reply with OK")
        print(f"{agent:10} {llm.model_for('agent', agent):26} OK")
    except Exception as e:
        print(f"{agent:10} {llm.model_for('agent', agent):26} FAILED: {str(e)[:120]}")