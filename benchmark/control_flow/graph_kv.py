"""Model-free Entry parser -> streamed generate -> native HTTP output."""
from omni_flow.control_flow.sdk.graph import GlobalParameters, Placeholder, Role

kv_cache = GlobalParameters(recomputable=True)
worker = Role(launch_order=0)
entry = Role(launch_order=1)
request = Placeholder()
start = Placeholder()
count, offset, input_ids = entry.parse_request(inputs=[request, start])
value = worker.generate(inputs=[count, offset, input_ids],
    input_name_map={'count': 'request', 'offset': 'start'}, global_parameters=[kv_cache])
entry._graph_call(name='run', inputs=[request, start], wait_outputs=[value])
