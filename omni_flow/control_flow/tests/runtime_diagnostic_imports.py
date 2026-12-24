"""Make historical diagnostic observations explicit in temporary test copies."""
import ast


def adapt(source):
    tree = ast.parse(source)
    used = set()
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line.encode('utf-8')))
    edits = []

    def edit(original, replacement):
        start = offsets[original.lineno - 1] + original.col_offset
        end = offsets[original.end_lineno - 1] + original.end_col_offset
        edits.append((start, end, replacement))
        return replacement

    class DiagnosticReads(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if (isinstance(node.func, ast.Name) and node.func.id == 'getattr' and node.args
                    and (isinstance(node.args[0], ast.Name) and node.args[0].id in {'context', 'other', 'ctx'}
                         or isinstance(node.args[0], ast.Attribute) and node.args[0].attr == '_context')):
                used.add('context_diagnostics')
                node.args[0] = ast.Call(func=ast.Name(id='_native_diagnostic_context_diagnostics', ctx=ast.Load()), args=[node.args[0]], keywords=[])
                return edit(node, node)
            return node

        def visit_Attribute(self, node):
            self.generic_visit(node)
            names = {'coordinators': 'coordinators', '_runtime_pool': 'runtime_pool',
                     'gc_scheduler': 'scheduler'}
            if node.attr in {'_started_coordinators', '_maybe_schedule_remote_hard_orphan', '_cancel_remote_retire_timers', '_open_leases', '_remote_retiring', '_idle_release_error', '_maybe_schedule_remote_idle', 'lifecycle', '_finish_task', '_registered_handler_nodes', '_closing', '_work_quiescent', '_source_task', '_heavy_drain_task', '_remote_idle_cleanup_handle', '_locally_quiescent', '_idle_release_pending', '_remote_hard_orphan_handle', '_work_ledger', '_work_flush_task', '_work_incomplete_event', '_resource_release_uncertain', '_work_aborted', '_inbound_delivery_depth', '_nodes_retaining_request_data', '_work_inputs', '_idle_release_task', '_work_failed_batches', '_finished', '_heavy_state_drained', '_work_outputs'}:
                used.add('context_diagnostics')
                node.value = ast.Call(func=ast.Name(id='_native_diagnostic_context_diagnostics', ctx=ast.Load()), args=[node.value], keywords=[])
                return edit(node, node)
            if isinstance(node.ctx, ast.Load) and node.attr in names:
                name = names[node.attr]
                used.add(name)
                return edit(node, ast.copy_location(ast.Call(
                    func=ast.Name(id='_native_diagnostic_' + name, ctx=ast.Load()),
                    args=[node.value], keywords=[]), node))
            return node

    tree = DiagnosticReads().visit(tree)
    if not used:
        return source
    import_node = ast.ImportFrom(
        module='omni_flow.control_flow.tests.runtime_diagnostics', level=0,
        names=[ast.alias(name=name, asname='_native_diagnostic_' + name) for name in sorted(used)])
    index = 0
    while index < len(tree.body) and (
        isinstance(tree.body[index], ast.Expr) and isinstance(tree.body[index].value, ast.Constant)
        or isinstance(tree.body[index], ast.ImportFrom) and tree.body[index].module == '__future__'
    ):
        index += 1
    insertion = offsets[tree.body[index - 1].end_lineno] if index else 0
    edits.sort(key=lambda item: (item[0], -item[1]))
    outer = []
    for start, end, replacement in edits:
        if not outer or start >= outer[-1][1]:
            outer.append((start, end, ast.unparse(ast.fix_missing_locations(replacement))))
    raw = source.encode('utf-8')
    for start, end, replacement in reversed(outer):
        raw = raw[:start] + replacement.encode('utf-8') + raw[end:]
    statement = (ast.unparse(import_node) + '\n').encode('utf-8')
    return (raw[:insertion] + statement + raw[insertion:]).decode('utf-8')
