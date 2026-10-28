"""Strategy-aware event instrumentation; source computations are preserved."""
import functools
import hashlib
import importlib
import inspect
import re
from contextvars import ContextVar
import numpy as np
import work_trace as trace


def _parameters(bound):
    for key in ('parameters','params','params_k','theta','point','x','optimized_params','local_parameters'):
        if key in bound:
            try:return np.asarray(bound[key],dtype=float).reshape(-1).tolist()
            except (TypeError,ValueError):pass
    return None


def owner_context(owner,bound=None):
    bound=bound or {};fields={}
    path=str(getattr(getattr(owner,'checkpoint_manager',None),'checkpoint_path',''))
    if path:
        fields['checkpoint_namespace']=path
        match=re.search(r'scf_(\d+)_cluster_(\d+)',path);block=re.search(r'block_(\d+)',path)
        if match:fields.update(sweep=int(match[1]),partition_id=int(match[2]))
        elif block:fields['partition_id']=int(block[1])
    for attr,key in (('_checkpoint_epoch','epoch'),('_checkpoint_stage_idx','stage_id')):
        if hasattr(owner,attr):fields[key]=getattr(owner,attr)
    for key in ('k','block_index','block_idx','cluster_index'):
        if key in bound:fields['partition_id']=int(bound[key]);break
    for key in ('side','descriptor','op','candidate'):
        if key in bound:fields[key]=bound[key]
    if hasattr(owner,'selected_ops'):
        fields['topology_id']=trace.topology(owner.selected_ops)
        fields['adapt_step']=int(getattr(owner,'_checkpoint_outer_state',{}).get('step',getattr(owner,'adapt_steps',0)))+1
    elif hasattr(owner,'operations_a'):
        fields['adapt_step']=int(getattr(owner,'adapt_steps',0))
        fields['topology_id']=trace.topology(dict(a=bound.get('operations_a',owner.operations_a),b=bound.get('operations_b',owner.operations_b)))
    elif hasattr(owner,'cluster_selected_ops'):
        fields['topology_id']=trace.topology(owner.cluster_selected_ops)
    if hasattr(owner,'num_qubits'):fields['qubits']=int(owner.num_qubits)
    if 'partition_id' in fields:
        i=fields['partition_id'];blocks=getattr(owner,'_hamiltonian_blocks_cache',None) or getattr(owner,'clusters',None)
        if blocks and 0<=i<len(blocks):fields['logical_qubits']=list(blocks[i]);fields['qubits']=len(blocks[i])
    fields.setdefault('stage_id','local' if 'partition_id' in fields else 'global')
    return fields


def wrap(cls,name,event,*,role=None,energy_scope=None,scalar=False,first=False,after=None):
    original=getattr(cls,name,None)
    if original is None or getattr(original,'_work_instrumented',False):return
    signature=inspect.signature(original)
    @functools.wraps(original)
    def measured(self,*args,**kwargs):
        if not trace.enabled():return original(self,*args,**kwargs)
        bound=signature.bind(self,*args,**kwargs).arguments
        fields=owner_context(self,bound)
        if event=='global_solve':fields['stage_id']='global'
        if event=='warmup':fields['stage_id']='warmup'
        if role is not None:fields['role']=role
        if energy_scope is not None:fields['energy_scope']=energy_scope
        if 'global_refinement' in fields.get('checkpoint_namespace',''):
            fields.update(energy_scope='full_hamiltonian', stage_id='global', independent_partition=False)
        params=_parameters(bound)
        if params is None and event=='pool_gradient':params=np.asarray(getattr(self,'params',[]),dtype=float).tolist()
        if params is None and event=='energy_reconstruction' and hasattr(self,'cluster_params'):
            params=[float(v) for block in self.cluster_params for v in block]
        info={'operation':f'{cls.__name__}.{name}'}
        if 'coefficients' in bound:info['reconstruction_coefficients']=np.asarray(bound['coefficients']).tolist()
        if params is not None:info.update(parameters=params,parameter_count=len(params))
        with trace.scope(**fields):
            if event=='strategy':
                blocks=getattr(self,'blocks',None) or getattr(self,'clusters',None)
                if blocks:
                    trace.point('partition_plan',partitions=[list(b) for b in blocks],
                        independent=type(self).__name__=='PartitionedVQE')
                elif hasattr(self,'partition_a'):
                    trace.point('partition_plan',partitions=[list(self.partition_a),list(self.partition_b)],
                        independent=False,reconstruction='entanglement_forging')
            nested=trace.context().get('inside_energy',False)
            actual='energy_component' if event=='energy_evaluation' and nested else event
            with trace.Span(actual,**info) as span:
                with trace.scope(inside_energy=True) if event=='energy_evaluation' else trace.scope():
                    result=original(self,*args,**kwargs)
                if scalar:span.result['energy' if event in ('energy_evaluation','energy_reconstruction') else 'value']=float(result[0] if first else result)
                if event=='energy_evaluation' and first:
                    span.result['state_parameters']=np.asarray(result[1]).tolist()
                    span.result['state_parameter_count']=len(result[1])
                if after is not None:after(self,bound,result,span)
            ctx=trace.context()
            if scalar and event in ('energy_evaluation','energy_reconstruction'):
                value=float(result[0] if first else result)
                if ctx.get('energy_scope')=='full_hamiltonian' and ctx.get('role') not in ('gradient_probe','pool_selection','calibration_probe') and not nested:
                    trace.point('global_energy',energy=value,energy_scope='full_hamiltonian',source_event_id=span.id,construction='evaluated_global_state')
                if ctx.get('independent_partition') and ctx.get('role')=='objective' and not nested:
                    trace.block_energy(ctx['partition_id'],value,epoch=ctx.get('epoch'),parameters=params)
            return result
    measured._work_instrumented=True
    setattr(cls,name,measured)


def _partition_model(owner,bound,result,span):
    blocks=owner._hamiltonian_blocks_cache
    trace.register_blocks(blocks);span.result['partitions']=[list(b) for b in blocks]


def _local_energy(owner,bound,result,span):
    ctx=trace.context()
    if ctx.get('role') not in ('gradient_probe','calibration_probe'):
        trace.block_energy(bound['k'],float(result),epoch=getattr(owner,'_checkpoint_epoch',None),parameters=bound['params_k'],initial=ctx.get('role')=='initialization')


def _retained_block(owner,bound,result,span):
    k=bound['k']
    trace.block_energy(k,float(result),epoch=getattr(owner,'_checkpoint_epoch',None),
                      parameters=owner._block_params[k],initial=True)


def _adapt_done(owner,bound,result,span):
    history,params,_,_=result
    if history:
        saved=getattr(owner,'_checkpoint_outer_state',{})
        energy=float(saved.get('best_energy',min(history)));span.result['retained_energy']=energy
        span.result['retained_parameters']=np.asarray(params).tolist()
        # selected_ops remains the last trial topology in the source solver;
        # the returned best state can use an earlier, shorter operator prefix.
        best_ops=saved.get('best_ops',owner.selected_ops[:len(params)])
        if len(best_ops)!=len(params):raise RuntimeError('Retained ADAPT operators and parameters differ in length')
        final_topology=trace.topology(best_ops)
        span.result['retained_topology_id']=final_topology
        span.result['completed_adapt_steps']=getattr(owner,'adapt_steps',None)
        with trace.scope(topology_id=final_topology,adapt_step=getattr(owner,'adapt_steps',None)):
            if trace.context().get('independent_partition'):
                trace.block_energy(trace.context()['partition_id'],energy,parameters=params,initial=True)


def _adapt_step(owner,bound,result,span):
    params,energy=result
    trace.point('adapt_step_completed',energy=float(energy),parameters=np.asarray(params).tolist(),
                parameter_count=len(params),source_event_id=span.id)


# Metadata lives only during a fragment-family call, whose kernels stay alive.
# Equal circuits on different logical blocks must retain distinct labels.
_kernels=ContextVar('work_kernel_metadata',default=None)
def kernel_key(kernel):return hashlib.sha256(str(kernel).encode()).hexdigest()
def register_kernel(kernel,**metadata):
    key=kernel_key(kernel)
    registry=_kernels.get()
    if registry is not None:registry[id(kernel)]=dict(metadata,circuit_id=key)
    return key
def kernel_metadata(kernel):
    registry=_kernels.get()
    if registry is not None and id(kernel) in registry:return registry[id(kernel)]
    return dict(circuit_id=kernel_key(kernel))


def _wrap_forging_family(cls):
    original=cls._sample_family
    @functools.wraps(original)
    def family(self,side,theta):
        token=_kernels.set({})
        try:
            block=list(self.partition_a if side=='a' else self.partition_b)
            with trace.scope(fragment_id=side,fragment_side=side,
                logical_qubits=block,qubits=len(block)):
                return original(self,side,theta)
        finally:_kernels.reset(token)
    cls._sample_family=family
    original_kernel=cls._kernel
    @functools.wraps(original_kernel)
    def kernel(self,side,descriptor):
        result=original_kernel(self,side,descriptor)
        block=list(self.partition_a if side=='a' else self.partition_b)
        register_kernel(result,fragment_id=side,fragment_descriptor=descriptor,logical_qubits=block,qubits=len(block))
        return result
    cls._kernel=kernel


def install(method):
    if method in ('pvqe','classically-split-vqe','entanglement-forging-vqe','edef-adapt-vqe'):
        m=importlib.import_module('Qiskit_VQE.published_baselines')
        for cls in (m.PartitionedVQE,m.EntanglementForgingVQE,m.EDEFAdaptVQE,m.ExtendedClassicallySplitVQE):
            wrap(cls,'run_vqe','strategy',role='initialization',energy_scope='full_hamiltonian')
            wrap(cls,'get_probability_distribution','readout',role='readout')
        original=m.PartitionedVQE._sample_blocks
        @functools.wraps(original)
        def blocks(self,*args,**kwargs):
            token=_kernels.set({})
            try:
                for i,(kernel,block) in enumerate(zip(self.kernels,self.blocks)):
                    register_kernel(kernel,fragment_id=i,logical_qubits=list(block),qubits=len(block))
                return original(self,*args,**kwargs)
            finally:_kernels.reset(token)
        m.PartitionedVQE._sample_blocks=blocks
        for cls in (m.PartitionedVQE,m.EntanglementForgingVQE,m.ExtendedClassicallySplitVQE):
            wrap(cls,'_evaluate','energy_evaluation',scalar=True,first=True,energy_scope='full_hamiltonian')
        wrap(m.EntanglementForgingVQE,'_reconstruct','reconstruction')
        _wrap_forging_family(m.EntanglementForgingVQE)
        wrap(m.EDEFAdaptVQE,'_energy_probe','energy_evaluation',role='pool_selection',energy_scope='full_hamiltonian',scalar=True)
        wrap(m.EDEFAdaptVQE,'_candidate_gradients','pool_scan',role='pool_selection')
    elif method=='eqc-vqe':
        cls=importlib.import_module('Qiskit_VQE.eqc_vqe').EQCVQE
        wrap(cls,'run_vqe','strategy',role='initialization',energy_scope='full_hamiltonian')
        wrap(cls,'_prebuild_all_kernels','warmup',role='warmup')
        wrap(cls,'_energy','energy_evaluation',scalar=True,energy_scope='full_hamiltonian')
    elif method in ('seq-vqe','cvar-vqe','sharc-vqe'):
        cls=importlib.import_module('Qiskit_VQE.cudaq').CUDAQVQE
        wrap(cls,'run_vqe','strategy',role='initialization',energy_scope='full_hamiltonian')
        wrap(cls,'_prebuild_all_kernels','warmup',role='warmup')
        wrap(cls,'observe_energy','energy_evaluation',scalar=True,energy_scope='full_hamiltonian')
        if method=='cvar-vqe':
            cls=importlib.import_module('Qiskit_VQE.cvar_vqe').CVaRVQE
            wrap(cls,'_cvar_energy','energy_evaluation',scalar=True,energy_scope='full_hamiltonian')
        if method=='sharc-vqe':
            cls=importlib.import_module('Qiskit_VQE.sharc_vqe').SHARCVQE
            wrap(cls,'_fit_refined_hamiltonian','hamiltonian_fit',role='hamiltonian_fit')
            def corrected(owner,bound,result,span):
                span.result['energy']=float(owner.corrected_energy)
                trace.point('global_energy',energy=float(owner.corrected_energy),
                    energy_scope='full_hamiltonian',source_event_id=span.id,construction='sharc_final_correction')
            wrap(cls,'_apply_final_correction','final_correction',role='final_correction',after=corrected)
            wrap(cls,'_observe_operator','energy_evaluation',scalar=True,energy_scope='hamiltonian_component')
    elif method=='sieve-vqe':
        cls=importlib.import_module('Qiskit_VQE.subspace_vqe').SubspaceVQE
        wrap(cls,'run_vqe','strategy',role='initialization',energy_scope='full_hamiltonian')
        wrap(cls,'_build_block_local_model','partition_setup',after=_partition_model)
        wrap(cls,'_optimize_block_local','partition_solve',role='partition_optimization',energy_scope='local_hamiltonian',after=_retained_block)
        wrap(cls,'_evaluate_block_energy_local','energy_evaluation',scalar=True,energy_scope='local_hamiltonian',after=_local_energy)
        wrap(cls,'_evaluate_energy','energy_evaluation',scalar=True,energy_scope='full_hamiltonian')
        wrap(cls,'_global_refinement','global_solve',role='global_optimization',energy_scope='full_hamiltonian')
    if method in ('adapt-vqe','sieve-adapt-vqe','cluster-vqe'):
        cls=importlib.import_module('Qiskit_VQE.adapt_vqe').AdaptVQE
        wrap(cls,'run_vqe','adapt_solve',role='initialization',after=_adapt_done)
        wrap(cls,'_cobyla_optimize','adapt_inner_solve',role='partition_optimization' if method!='adapt-vqe' else 'optimization',after=_adapt_step)
        wrap(cls,'_observe','energy_evaluation',scalar=True,energy_scope='full_hamiltonian' if method=='adapt-vqe' else 'local_hamiltonian')
        wrap(cls,'_candidate_gradient','pool_gradient',role='pool_selection',scalar=True)
        if method=='sieve-adapt-vqe':
            cls=importlib.import_module('Qiskit_VQE.sieve_adapt_vqe').SieveAdaptVQE
            wrap(cls,'run_vqe','strategy',role='initialization')
        if method=='cluster-vqe':
            cls=importlib.import_module('Qiskit_VQE.cluster_adapt_vqe').ClusterAdaptVQE
            original=cls._populate_memo
            @functools.wraps(original)
            def populate(self,global_labels,states,memo):
                token=_kernels.set({})
                try:
                    for i,((kernel,_),block) in enumerate(zip(states,self.clusters)):
                        register_kernel(kernel,partition_id=i,fragment_id=i,logical_qubits=list(block),qubits=len(block))
                    return original(self,global_labels,states,memo)
                finally:_kernels.reset(token)
            cls._populate_memo=populate
            wrap(cls,'run_vqe','strategy',role='initialization')
            wrap(cls,'_measure_cluster_factors','boundary_update',role='boundary_update')
            wrap(cls,'_fresh_full_energy','global_reconstruction',role='global_reconstruction')
            wrap(cls,'_energy_from_expectations','energy_reconstruction',scalar=True,energy_scope='full_hamiltonian')
    try:
        m=importlib.import_module('Qiskit_VQE.measure')
        wrap(m.CudaqStateCalculator,'get_probability_distribution','readout',role='readout')
    except (ImportError,AttributeError):pass
    if method in ('sieve-vqe','sieve-adapt-vqe'):
        m=importlib.import_module('Qiskit_VQE.block_readout')
        original=m.sample_product_blocks
        @functools.wraps(original)
        def read_blocks(blocks,*args,**kwargs):
            blocks=list(blocks);token=_kernels.set({})
            try:
                for i,(block,kernel,_) in enumerate(blocks):
                    register_kernel(kernel,partition_id=i,fragment_id=i,logical_qubits=list(block),qubits=len(block))
                return original(blocks,*args,**kwargs)
            finally:_kernels.reset(token)
        m.sample_product_blocks=read_blocks


def install_backend():
    import cudaq
    for name in ('observe','observe_async','sample','sample_async'):
        original=getattr(cudaq,name)
        def make(original,name):
            @functools.wraps(original)
            def call(*args,**kwargs):
                if not trace.enabled():return original(*args,**kwargs)
                params=np.asarray(args[1:] if name.startswith('sample') else args[2:],dtype=float).reshape(-1).tolist()
                info=kernel_metadata(args[0])
                with trace.scope(**info):
                    span=trace.Span('backend_call',operation=name,parameters=params,parameter_count=len(params),
                        shots=int(__import__('os').environ.get('VQE_SHOTS',kwargs.get('shots_count',-1))),
                        requested_shots=kwargs.get('shots_count'))
                    span.__enter__()
                    try:result=original(*args,**kwargs)
                    except BaseException as exc:
                        span.__exit__(type(exc),exc,exc.__traceback__);raise
                    if name.endswith('_async'):
                        trace._parent.reset(span.token);span.token=None
                        class Future:
                            def __init__(self):self.done=False
                            def get(self):
                                try:out=result.get()
                                except BaseException as exc:
                                    if not self.done:span.__exit__(type(exc),exc,exc.__traceback__);self.done=True
                                    raise
                                if not self.done:
                                    if name.startswith('observe'):span.result['observable_expectation']=float(out.expectation())
                                    span.__exit__(None,None,None);self.done=True
                                return out
                            def __getattr__(self,key):return getattr(result,key)
                        return Future()
                    if name.startswith('observe'):span.result['observable_expectation']=float(result.expectation())
                    span.__exit__(None,None,None)
                    return result
            return call
        setattr(cudaq,name,make(original,name))


def optimizer_context(fun):
    owner=getattr(fun,'__self__',None)
    cells=inspect.getclosurevars(fun).nonlocals if inspect.isfunction(fun) else {}
    owner=owner or cells.get('self')
    return owner_context(owner,cells) if owner is not None else {}


def gradient(fun):
    @functools.wraps(fun)
    def measured(x):
        with trace.scope(role='gradient'):
            with trace.Span('gradient_evaluation',parameters=np.asarray(x).tolist(),parameter_count=len(x)) as span:
                result=fun(x)
                span.result['gradient']=np.asarray(result).tolist()
                return result
    return measured
