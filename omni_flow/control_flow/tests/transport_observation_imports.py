"""Translate archived transport observations to native-owner test diagnostics."""
import ast


def rewrite_transport_observation(source):
    if not any(name in source for name in ('.handlers', '._pending_receives', '._origins', '.capacity_waiters')):
        return source
    tree = ast.parse(source)
    used = set()

    def invoke(name, owner):
        used.add(name)
        return ast.Call(func=ast.Name(id='_observe_' + name, ctx=ast.Load()), args=[owner], keywords=[])

    class Rewrite(ast.NodeTransformer):
        def visit_Call(self, node):
            # The old mutable view's wait method used to be the real wait hook.
            # Patch the real callback bridge, so this assertion still sees IO waits.
            if (isinstance(node.func, ast.Attribute) and node.func.attr == 'setattr'
                    and len(node.args) >= 3 and isinstance(node.args[0], ast.Attribute)
                    and node.args[0].attr == 'capacity_waiters'
                    and isinstance(node.args[0].value, ast.Attribute)
                    and node.args[0].value.attr == 'handlers'
                    and isinstance(node.args[1], ast.Constant) and node.args[1].value == 'wait'):
                node.args[0] = node.args[0].value.value
                node.args[1] = ast.Constant(value='wait_capacity')
            return self.generic_visit(node)

        def visit_Attribute(self, node):
            node = self.generic_visit(node)
            if not isinstance(node.ctx, ast.Load):
                return node
            mapping = {'handlers': 'transport_handlers', '_pending_receives': 'pending_receives',
                       '_origins': 'origins', 'capacity_waiters': 'capacity_waiters'}
            if node.attr in mapping:
                return ast.copy_location(invoke(mapping[node.attr], node.value), node)
            return node

    tree = Rewrite().visit(tree)
    if not used:
        return source
    statement = ast.ImportFrom(module='omni_flow.control_flow.tests.transport_diagnostics',
        names=[ast.alias(name=name, asname='_observe_' + name) for name in sorted(used)], level=0)
    position = 0
    while position < len(tree.body) and (isinstance(tree.body[position], ast.ImportFrom)
            and tree.body[position].module == '__future__' or isinstance(tree.body[position], ast.Expr)
            and isinstance(tree.body[position].value, ast.Constant) and isinstance(tree.body[position].value.value, str)):
        position += 1
    tree.body.insert(position, statement)
    return ast.unparse(ast.fix_missing_locations(tree)) + '\n'
