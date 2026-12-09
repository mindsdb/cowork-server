"""The correction instruction shared by the Factory MCP server and engine launch."""

MEMORY_PROPOSAL_INSTRUCTION = (
    "When the user corrects you or states a preference for later work, call memory_propose once "
    "with the rule and the user's exact typed words as quote, without asking first, then keep working. "
    "A one-off instruction for the current task is not a rule."
)
