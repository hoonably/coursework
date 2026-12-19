"""Local syntactic control and def/use edges for a candidate's enclosing method."""
import re


def text(node, limit=160):
    return " ".join(node.text.decode(errors="replace").split())[:limit] if node else ""


def identifiers(node):
    result = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if n.type in ("identifier","field_identifier"):
            result.add(text(n))
        elif n.is_named:
            stack.extend(n.named_children)
    return result


def context(expr, fun):
    uses = identifiers(expr)
    controls, assignments, calls, successors = [], [], set(), []
    child = expr
    while child != fun and child.parent:
        parent = child.parent
        if parent.type in {"if_statement","while_statement","for_statement","do_statement",
                           "switch_statement","switch_expression","conditional_expression","ternary_expression"}:
            condition = parent.child_by_field_name("condition")
            if condition:
                branch = next((name for name in ("condition","consequence","alternative","body")
                               if parent.child_by_field_name(name)==child), "nested")
                controls.append([parent.type,branch,text(condition)])
        if not successors and child.next_named_sibling and parent.type in ("block","compound_statement"):
            successors.append(text(child.next_named_sibling))
        child = parent
    stack = [fun]
    while stack:
        n = stack.pop()
        if n.start_byte > expr.end_byte:
            continue
        if n.type in ("assignment_expression","init_declarator","variable_declarator","update_expression"):
            lhs = n.child_by_field_name("left") or n.child_by_field_name("name") or n.child_by_field_name("declarator")
            if lhs and (common := uses.intersection(identifiers(lhs))) and n.end_byte <= expr.start_byte:
                assignments.append((n.start_byte, sorted(common), text(n)))
        if n.type in ("call_expression","method_invocation"):
            fn = n.child_by_field_name("function") or n.child_by_field_name("name")
            if fn:
                calls.add(text(fn,60))
        stack.extend(n.named_children)
    header = fun.text.split(b"{",1)[0].decode(errors="replace")
    return {"method_header":" ".join(header.split())[:220],"control_edges":controls[:4],
            "prior_writes":[[v,s] for _,v,s in sorted(assignments,reverse=True)[:4]],
            "operand_names":sorted(uses)[:12],"preceding_calls":sorted(calls)[:12],
            "next_statement":successors, "method_lines":[fun.start_point.row+1,fun.end_point.row+1]}
