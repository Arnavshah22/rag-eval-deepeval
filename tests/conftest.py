import os

# Dummy values: the clients need a key to exist, and no test calls the network.
os.environ["OPENAI_API_KEY"] = "test"
os.environ["ANTHROPIC_API_KEY"] = "test"
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"
