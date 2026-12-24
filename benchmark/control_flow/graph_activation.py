"""One dependency-triggered relay activation per generated value, no sleeps."""
from omni_flow.control_flow.sdk.graph import Placeholder, Role, SessionLoadBalance
worker = Role(launch_order=0)
entry = Role(launch_order=1)
request = Placeholder()
start = Placeholder()
value = worker.generate(inputs=[request, start])
value = worker.relay(inputs=[value], load_balance=SessionLoadBalance())
entry._graph_call(name='run', inputs=[request, start], wait_outputs=[value])
