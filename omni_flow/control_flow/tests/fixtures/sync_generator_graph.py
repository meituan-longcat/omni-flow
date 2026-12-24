from omni_flow.control_flow.sdk.graph import Role, Placeholder, SessionLoadBalance
entry=Role();worker=Role();input_request=Placeholder()
full_text_ids,request_step,max_new_tokens,sampling_params,input_extra_infos=entry.parse_request(inputs_or=[[input_request]],config={'join_mode':True})
output_text,output_tokens,step=worker.generate(inputs_or=[[full_text_ids,request_step,max_new_tokens,sampling_params,input_extra_infos]],load_balance=SessionLoadBalance())
entry._graph_call(name='run',inputs=[input_request],wait_outputs=[output_text,output_tokens,step])
