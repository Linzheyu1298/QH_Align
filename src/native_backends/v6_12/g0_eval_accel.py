import sys, ast, copy, textwrap, inspect, types, torch

def split_native_method(native_model):
    method=type(native_model).infer_action
    filename=inspect.getsourcefile(method);source=textwrap.dedent(inspect.getsource(method))
    node=ast.parse(source).body[0]
    candidates=[i for i,n in enumerate(node.body) if isinstance(n,ast.Assign)
        and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='action'
        and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='torch.randn']
    assert len(candidates)==1,(filename,candidates)
    split=candidates[0];noise_statement=node.body[split]
    prefix=copy.deepcopy(node);prefix.name='_native_prefix';prefix.decorator_list=[]
    names=('action_mask','action_position_ids','kv_caches','bsz','device','dtype')
    prefix.body=copy.deepcopy(node.body[:split])+[ast.Return(ast.Dict(
        keys=[ast.Constant(n) for n in names],values=[ast.Name(n,ast.Load()) for n in names]))]
    suffix=copy.deepcopy(node);suffix.name='_native_euler';suffix.decorator_list=[]
    suffix.args=ast.arguments(posonlyargs=[],args=[ast.arg(n) for n in ('self','action')+names],
        vararg=None,kwonlyargs=[],kw_defaults=[],kwarg=None,defaults=[])
    suffix.body=copy.deepcopy(node.body[split+1:])
    unit=ast.fix_missing_locations(ast.Module(body=[prefix,suffix],type_ignores=[]))
    namespace=dict(vars(sys.modules[method.__module__]))
    exec(compile(unit,filename,'exec'),namespace)
    return namespace[prefix.name],namespace[suffix.name],dict(source_file=filename,
        original_method=source,native_prefix=ast.unparse(prefix),native_euler=ast.unparse(suffix),
        native_noise_statement=ast.unparse(noise_statement),
        split_rule='original AST statements; prefill before the sole native torch.randn; Euler statements after it unchanged')
