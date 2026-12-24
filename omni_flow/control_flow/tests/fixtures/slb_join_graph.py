"""A source is both a join anchor and a direct input provider."""
from omni_flow.control_flow.sdk.graph import Role, Placeholder, SessionLoadBalance
entry = Role()
worker = Role()
input_request = Placeholder()
full_text_ids = entry.parse_request(inputs_or=[[input_request]])
derived = worker.transform(inputs_or=[[full_text_ids]])
output_text, output_tokens, step = worker.generate(
    inputs_or=[[full_text_ids, derived]], load_balance=SessionLoadBalance())
entry._graph_call(name='run', inputs=[input_request], wait_outputs=[output_text, output_tokens, step])
