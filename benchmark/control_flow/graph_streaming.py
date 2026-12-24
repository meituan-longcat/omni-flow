"""Entry -> model-free generate -> Entry, one integer per stream frame."""
from omni_flow.control_flow.sdk.graph import Placeholder, Role

worker = Role(launch_order=0)
entry = Role(launch_order=1)
request = Placeholder()
start = Placeholder()
value = worker.generate(inputs=[request, start])
entry._graph_call(name="run", inputs=[request, start], wait_outputs=[value])
