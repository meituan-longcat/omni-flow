"""Camera control graph, independent of Encoder/Decoder and generation order."""
from omni_flow.control_flow.sdk.graph import Placeholder, RoleRef, SessionLoadBalance

diffusion = RoleRef()
entry = RoleRef()
camera_command = Placeholder()
camera_ack = diffusion.update_camera(
    inputs=[camera_command], load_balance=SessionLoadBalance(keep_sequential_order=False),
)
entry._graph_call(name="update_lingbot_world_camera", inputs=[camera_command], wait_outputs=[camera_ack])
