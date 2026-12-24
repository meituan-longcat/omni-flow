"""Smallest deployed graph: entry -> real worker Role -> entry."""

from omni_flow.control_flow.sdk.graph import Placeholder, Role

worker = Role(launch_order=0)
entry = Role(launch_order=1)
request = Placeholder()
value = worker.constant(inputs=[request])
entry._graph_call(name="run", inputs=[request], wait_outputs=[value])
