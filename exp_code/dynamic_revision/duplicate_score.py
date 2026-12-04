"""Bounded function-only grading for MBPP19; no imports or arbitrary calls."""
import ast
import re


PROBES = ([1,2,3,4,5], [1,2,3,4,4], [1,1,2,2,3,3,4,4,5], [], [0], [1,1], [2,1,2])


def evaluate(text, unique=False):
    match = re.search(r'def test_duplicate\([^\n]*\):\n(?:[ \t]+[^\n]*\n|[ \t]*\n)*?[ \t]+return[^\n]*',
                      text.replace('\r\n','\n'))
    if not match:
        return dict(parseable=False, correct=False, tests_passed=0, tests_total=len(PROBES), status='unavailable')
    try:
        tree = ast.parse(match.group())
        allowed = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Expr, ast.Constant,
                   ast.Return, ast.Assign, ast.Name, ast.Load, ast.Store, ast.Call, ast.Compare,
                   ast.Eq, ast.NotEq, ast.Lt, ast.Gt, ast.LtE, ast.GtE, ast.UnaryOp, ast.Not)
        for node in ast.walk(tree):
            if not isinstance(node, allowed):
                raise ValueError('Unsupported syntax')
            if isinstance(node, ast.Name) and node.id.startswith('__'):
                raise ValueError('Unsupported name')
            if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name)
                    or node.func.id not in ('len','set') or node.keywords):
                raise ValueError('Unsupported call')
        namespace = {'__builtins__':{'len':len,'set':set}}
        exec(compile(tree, '<isolated duplicate predicate>', 'exec'), namespace)
        results = []
        for values in PROBES:
            expected = len(set(values)) == len(values) if unique else len(set(values)) != len(values)
            try:
                actual = namespace['test_duplicate'](list(values))
                passed = type(actual) is bool and actual == expected
            except Exception:
                passed = False
            results.append(passed)
        return dict(parseable=True, correct=all(results), tests_passed=sum(results),
                    tests_total=len(results), status='tested', results=results)
    except (ValueError, SyntaxError, TypeError, NameError) as error:
        return dict(parseable=False, correct=False, tests_passed=0, tests_total=len(PROBES),
                    status='unsupported_or_invalid: '+str(error))
