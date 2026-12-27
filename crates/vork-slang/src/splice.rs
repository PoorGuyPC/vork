//! Turn a prepared ray-generation program and the scene callables it dispatches
//! into one program without callable dispatches, without running Slang.
//!
//! `OpExecuteCallableKHR` hands a payload to a separately compiled program. The
//! direct form keeps both modules' code and replaces the hand-over: the payload
//! becomes private memory and the callable's entry an ordinary function.
//! Programs are matched to the caller's dispatches by the shape of the payload.

use anyhow::{Context, Result, bail, ensure};
use rspirv::binary::Assemble;
use rspirv::dr::{Block, Function, Instruction, Module, Operand};
use rspirv::spirv::{BuiltIn, Decoration, ExecutionModel, FunctionControl, Op, SelectionControl, StorageClass};
use std::collections::{BTreeMap, HashMap, HashSet};

fn load(code: &[u8]) -> Result<Module> {
    let mut loader = rspirv::dr::Loader::new();
    rspirv::binary::parse_bytes(code, &mut loader).map_err(|e| anyhow::anyhow!("read SPIR-V: {e}"))?;
    Ok(loader.module())
}

/// Types a module may declare only once.
fn unique_type(op: Op) -> bool {
    matches!(op, Op::TypeVoid | Op::TypeBool | Op::TypeInt | Op::TypeFloat | Op::TypeVector | Op::TypeMatrix
        | Op::TypeImage | Op::TypeSampler | Op::TypeSampledImage | Op::TypeFunction
        | Op::TypeAccelerationStructureKHR | Op::TypeRayQueryKHR)
}

fn id_of(operand: &Operand) -> Result<u32> {
    match operand { Operand::IdRef(id) => Ok(*id), other => bail!("expected an id, found {other:?}") }
}

fn global(module: &Module, id: u32) -> Result<&Instruction> {
    module.types_global_values.iter().find(|i| i.result_id == Some(id)).with_context(|| format!("no global %{id}"))
}

/// Members of a payload structure, compared between modules by shape.
fn shape(module: &Module, id: u32) -> Result<String> {
    let ty = global(module, id)?;
    let mut out = format!("{:?}(", ty.class.opcode);
    for operand in &ty.operands {
        match operand {
            Operand::IdRef(inner) => out += &shape(module, *inner)?,
            other => out += &format!("{other:?}"),
        }
        out.push(',');
    }
    Ok(out + ")")
}

fn variables(module: &Module, class: StorageClass) -> impl Iterator<Item = &Instruction> {
    module.types_global_values.iter()
        .filter(move |i| i.class.opcode == Op::Variable && i.operands[0] == Operand::StorageClass(class))
}

/// A payload variable and the structure it holds.
#[derive(Clone, Copy)]
struct Payload { variable: u32, ty: u32 }

fn payloads(module: &Module, class: StorageClass) -> Result<Vec<Payload>> {
    variables(module, class).map(|variable| {
        let pointer = global(module, variable.result_type.context("untyped variable")?)?;
        Ok(Payload { variable: variable.result_id.unwrap(), ty: id_of(&pointer.operands[1])? })
    }).collect()
}

fn decoration(module: &Module, id: u32, kind: Decoration) -> Option<&Operand> {
    module.annotations.iter().find(|i| i.class.opcode == Op::Decorate
        && i.operands[0] == Operand::IdRef(id) && i.operands[1] == Operand::Decoration(kind))?.operands.get(2)
}

/// Move payload variables, and every address derived from them, to private memory.
fn make_private(module: &mut Module, payloads: &[Payload], fresh: &mut dyn FnMut() -> u32) -> Result<()> {
    let pointees: HashMap<u32, u32> = module.types_global_values.iter().filter(|i| i.class.opcode == Op::TypePointer)
        .map(|i| Ok((i.result_id.unwrap(), id_of(&i.operands[1])?))).collect::<Result<_>>()?;
    let mut declared = Vec::new();
    let mut pointers = HashMap::new();
    let mut pointer = |ty: u32| *pointers.entry(ty).or_insert_with(|| {
        let id = fresh();
        declared.push(Instruction::new(Op::TypePointer, None, Some(id),
            vec![Operand::StorageClass(StorageClass::Private), Operand::IdRef(ty)]));
        id
    });
    let mut addresses: HashSet<u32> = payloads.iter().map(|p| p.variable).collect();
    let moved: Vec<_> = payloads.iter().map(|p| Instruction::new(Op::Variable, Some(pointer(p.ty)), Some(p.variable),
        vec![Operand::StorageClass(StorageClass::Private)])).collect();
    for instruction in module.functions.iter_mut().flat_map(|f| f.all_inst_iter_mut()) {
        for index in 0..instruction.operands.len() {
            let Operand::IdRef(id) = instruction.operands[index] else { continue };
            if !addresses.contains(&id) { continue; }
            match (instruction.class.opcode, index) {
                (Op::Load | Op::Store, 0) | (Op::ExecuteCallableKHR, 1) => {}
                (Op::AccessChain | Op::InBoundsAccessChain, 0) => {
                    let ty = instruction.result_type.context("untyped address")?;
                    instruction.result_type = Some(pointer(pointees[&ty]));
                    addresses.insert(instruction.result_id.unwrap());
                }
                (op, _) => bail!("{op:?} uses the address of a callable payload"),
            }
        }
    }
    let payload = |id: Option<u32>| payloads.iter().any(|p| id == Some(p.variable));
    module.types_global_values.retain(|i| !payload(i.result_id));
    module.types_global_values.extend(declared);
    module.types_global_values.extend(moved);
    module.annotations.retain(|i| !(i.operands.get(1) == Some(&Operand::Decoration(Decoration::Location))
        && matches!(i.operands[0], Operand::IdRef(id) if payload(Some(id)))));
    Ok(())
}

/// Resources by set and binding, and whether the module writes through them.
fn resources(module: &Module) -> Result<BTreeMap<(u32, u32), bool>> {
    let parameters: HashMap<u32, Vec<u32>> = module.functions.iter()
        .map(|f| (f.def.as_ref().unwrap().result_id.unwrap(), f.parameters.iter().map(|p| p.result_id.unwrap()).collect()))
        .collect();
    let id = |instruction: &Instruction, index: usize| match instruction.operands.get(index) {
        Some(Operand::IdRef(id)) => Some(*id),
        _ => None,
    };
    // Which values stand for the same memory, from the derived one to its source. A parameter stands for the
    // argument of every call, a phi or select for each of its inputs.
    let mut sources: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut written = Vec::new();
    for function in &module.functions {
        let result = function.def.as_ref().unwrap().result_id.unwrap();
        for instruction in function.all_inst_iter() {
            let mut from = |to: Option<u32>, source: Option<u32>| if let (Some(to), Some(source)) = (to, source) {
                sources.entry(to).or_default().push(source);
            };
            match instruction.class.opcode {
                Op::AccessChain | Op::InBoundsAccessChain | Op::PtrAccessChain | Op::CopyObject | Op::ImageTexelPointer | Op::Load =>
                    from(instruction.result_id, id(instruction, 0)),
                Op::Phi => (0..instruction.operands.len()).step_by(2).for_each(|i| from(instruction.result_id, id(instruction, i))),
                Op::Select => [1, 2].into_iter().for_each(|i| from(instruction.result_id, id(instruction, i))),
                Op::FunctionCall => {
                    let callee = id(instruction, 0).context("call without a function")?;
                    from(instruction.result_id, Some(callee));
                    for (i, &parameter) in parameters.get(&callee).context("call to an unknown function")?.iter().enumerate() {
                        from(Some(parameter), id(instruction, i + 1));
                    }
                }
                Op::ReturnValue => from(Some(result), id(instruction, 0)),
                Op::Store | Op::CopyMemory | Op::ImageWrite | Op::AtomicStore => written.extend(id(instruction, 0)),
                op if format!("{op:?}").starts_with("Atomic") && op != Op::AtomicLoad => written.extend(id(instruction, 0)),
                _ => {}
            }
        }
    }
    let mut writes = HashSet::new();
    while let Some(value) = written.pop() {
        if writes.insert(value) { written.extend(sources.get(&value).into_iter().flatten()); }
    }
    let mut out = BTreeMap::new();
    for variable in module.types_global_values.iter().filter(|i| i.class.opcode == Op::Variable) {
        let id = variable.result_id.unwrap();
        if let (Some(Operand::LiteralBit32(set)), Some(Operand::LiteralBit32(binding))) =
            (decoration(module, id, Decoration::DescriptorSet), decoration(module, id, Decoration::Binding)) {
            *out.entry((*set, *binding)).or_default() |= writes.contains(&id);
        }
    }
    Ok(out)
}

/// `callables` lists the binding-table slot and code of every program that
/// answers the caller's dispatches. The result dispatches none.
pub fn splice_callables(caller: &[u8], callables: &[(u32, &[u8])]) -> Result<Vec<u8>> {
    ensure!(!callables.is_empty(), "no callable to join");
    let mut module = load(caller)?;
    ensure!(module.header.as_ref().context("SPIR-V header")?.version() >= (1, 4), "joining programs needs SPIR-V 1.4");
    ensure!(module.entry_points.len() == 1, "caller has {} entry points", module.entry_points.len());

    // The payload decides which of the caller's dispatches a program answers.
    let mut kinds: Vec<(String, Vec<(u32, Module)>)> = Vec::new();
    for &(slot, code) in callables {
        let unit = load(code).with_context(|| format!("callable {slot}"))?;
        ensure!(unit.entry_points.len() == 1 && unit.entry_points[0].operands[0] == Operand::ExecutionModel(ExecutionModel::CallableKHR),
            "program {slot} is not a callable");
        let incoming = payloads(&unit, StorageClass::IncomingCallableDataKHR)?;
        let [incoming] = incoming.as_slice() else { bail!("callable {slot} receives {} payloads", incoming.len()) };
        ensure!(variables(&unit, StorageClass::CallableDataKHR).next().is_none(), "callable {slot} dispatches callables itself");
        let shape = shape(&unit, incoming.ty)?;
        match kinds.iter_mut().find(|(known, _)| *known == shape) {
            Some((_, units)) => units.push((slot, unit)),
            None => kinds.push((shape, vec![(slot, unit)])),
        }
    }
    for (shape, units) in kinds { join_kind(&mut module, &shape, units)?; }
    ensure!(!module.all_inst_iter().any(|i| i.class.opcode == Op::ExecuteCallableKHR), "caller dispatches a payload that no program takes");
    Ok(module.assemble().into_iter().flat_map(u32::to_le_bytes).collect())
}

/// Join the programs that take one kind of payload.
fn join_kind(module: &mut Module, wanted: &str, units: Vec<(u32, Module)>) -> Result<()> {
    let header = module.header.clone().context("SPIR-V header")?;
    let mut next = header.bound;
    let mut fresh = || { let id = next; next += 1; id };
    let mut targets = Vec::new();
    for payload in payloads(module, StorageClass::CallableDataKHR)? {
        if shape(module, payload.ty)? == wanted { targets.push(payload); }
    }
    ensure!(!targets.is_empty(), "caller never dispatches the payload of callable {}", units[0].0);
    make_private(module, &targets, &mut fresh)?;

    // What the joined module holds so far: the caller's, then each program's too.
    let mut used = resources(module)?;
    let mut inputs: HashMap<BuiltIn, u32> = variables(module, StorageClass::Input).filter_map(|i| {
        let id = i.result_id.unwrap();
        match decoration(module, id, Decoration::BuiltIn) { Some(Operand::BuiltIn(b)) => Some((*b, id)), _ => None }
    }).collect();
    let modes = |module: &Module| module.execution_modes.iter()
        .map(|i| (i.class.opcode, i.operands[1..].to_vec())).collect::<Vec<_>>();
    let caller_modes = modes(module);
    let mut types: HashMap<(Op, Vec<Operand>), u32> = module.types_global_values.iter().filter(|i| unique_type(i.class.opcode))
        .map(|i| ((i.class.opcode, i.operands.clone()), i.result_id.unwrap())).collect();
    struct Arm { slot: u32, entry: u32, payload: Payload, resets: Vec<(u32, u32)> }
    let mut arms = Vec::new();
    let mut interface = Vec::new();
    for (slot, mut unit) in units {
        // A program carries one memory model, one push block and one set of
        // float modes. A shared resource is two views of the same memory, so
        // no side may write it.
        ensure!(unit.memory_model.as_ref().map(|m| &m.operands) == module.memory_model.as_ref().map(|m| &m.operands)
            && unit.header.as_ref().map(|h| h.version()) == Some(header.version()), "callable {slot} targets another SPIR-V environment");
        if let Some((_, mode)) = modes(&unit).iter().find(|mode| !caller_modes.contains(mode)) {
            bail!("callable {slot} sets execution mode {mode:?}, which its caller doesn't");
        }
        ensure!(variables(&unit, StorageClass::PushConstant).next().is_none()
            || variables(module, StorageClass::PushConstant).next().is_none(),
            "callable {slot} and the program it joins both use push constants");
        for (binding, written) in resources(&unit)? {
            ensure!(!used.get(&binding).is_some_and(|&known| known || written),
                "callable {slot} shares resource {binding:?} with the program it joins, and one of them writes it");
            used.insert(binding, written);
        }

        let entry = id_of(&unit.entry_points[0].operands[1])?;
        let incoming = payloads(&unit, StorageClass::IncomingCallableDataKHR)?[0];
        let mut own = unit.header.as_ref().unwrap().bound;
        make_private(&mut unit, &[incoming], &mut || { let id = own; own += 1; id })?;

        let mut ids: HashMap<u32, u32> = HashMap::new();
        let mut dropped = HashSet::new();
        for variable in variables(&unit, StorageClass::Input) {
            let id = variable.result_id.unwrap();
            let Some(Operand::BuiltIn(builtin)) = decoration(&unit, id, Decoration::BuiltIn) else { continue };
            match inputs.get(builtin) {
                Some(&known) => { ids.insert(id, known); dropped.insert(id); }
                None => { let new = fresh(); ids.insert(id, new); inputs.insert(*builtin, new); }
            }
        }
        for id in unit.all_inst_iter().filter_map(|i| i.result_id) { ids.entry(id).or_insert_with(&mut fresh); }
        let remap = |ids: &HashMap<u32, u32>, i: &mut Instruction| -> Result<()> {
            for id in i.result_type.iter_mut().chain(i.result_id.iter_mut()).chain(i.operands.iter_mut().filter_map(Operand::id_ref_any_mut)) {
                *id = *ids.get(id).with_context(|| format!("callable {slot} uses undeclared %{id}"))?;
            }
            Ok(())
        };
        let mut globals = Vec::with_capacity(unit.types_global_values.len());
        for mut instruction in std::mem::take(&mut unit.types_global_values) {
            let original = instruction.result_id;
            if original.is_some_and(|id| dropped.contains(&id)) { continue; }
            remap(&ids, &mut instruction)?;
            if unique_type(instruction.class.opcode) {
                let key = (instruction.class.opcode, instruction.operands.clone());
                if let Some(&known) = types.get(&key) {
                    ids.insert(original.unwrap(), known);
                    dropped.insert(original.unwrap());
                    continue;
                }
                types.insert(key, instruction.result_id.unwrap());
            }
            globals.push(instruction);
        }
        // Each call of a separate program starts from its initial private values.
        let resets = globals.iter().filter(|i| i.class.opcode == Op::Variable && i.operands[0] == Operand::StorageClass(StorageClass::Private))
            .filter_map(|i| Some((i.result_id.unwrap(), id_of(i.operands.get(1)?).ok()?))).collect();
        interface.extend(globals.iter().filter(|i| i.class.opcode == Op::Variable).map(|i| Operand::IdRef(i.result_id.unwrap())));
        module.types_global_values.extend(globals);
        for mut instruction in unit.annotations {
            if matches!(instruction.operands.first(), Some(Operand::IdRef(id)) if dropped.contains(id)) { continue; }
            remap(&ids, &mut instruction)?;
            module.annotations.push(instruction);
        }
        for (from, to) in [(unit.ext_inst_imports, &mut module.ext_inst_imports), (unit.debug_string_source, &mut module.debug_string_source)] {
            for mut instruction in from {
                remap(&ids, &mut instruction)?;
                to.push(instruction);
            }
        }
        for (from, to) in [(unit.capabilities, &mut module.capabilities), (unit.extensions, &mut module.extensions)] {
            for instruction in from {
                if !to.iter().any(|known| known.operands == instruction.operands) { to.push(instruction); }
            }
        }
        for mut function in unit.functions {
            for instruction in function.all_inst_iter_mut() { remap(&ids, instruction)?; }
            module.functions.push(function);
        }
        arms.push(Arm { slot, entry: ids[&entry], resets,
            payload: Payload { variable: ids[&incoming.variable], ty: ids[&incoming.ty] } });
    }

    let mut unique = |module: &mut Module, op: Op, operands: Vec<Operand>, fresh: &mut dyn FnMut() -> u32| -> u32 {
        *types.entry((op, operands.clone())).or_insert_with(|| {
            let id = fresh();
            module.types_global_values.push(Instruction::new(op, None, Some(id), operands));
            id
        })
    };
    let void = unique(module, Op::TypeVoid, vec![], &mut fresh);
    let uint = unique(module, Op::TypeInt, vec![Operand::LiteralBit32(32), Operand::LiteralBit32(0)], &mut fresh);
    let signature = unique(module, Op::TypeFunction, vec![Operand::IdRef(void), Operand::IdRef(uint)], &mut fresh);
    let mut dispatchers = HashMap::new();
    for &Payload { variable: payload, ty } in &targets {
        let (function, slot, start, end) = (fresh(), fresh(), fresh(), fresh());
        let labels: Vec<u32> = arms.iter().map(|_| fresh()).collect();
        let mut body = |arm: &Arm, label: u32| {
            let (given, copy, call, returned, result) = (fresh(), fresh(), fresh(), fresh(), fresh());
            let id = Operand::IdRef;
            let mut code = vec![
                Instruction::new(Op::Load, Some(ty), Some(given), vec![id(payload)]),
                Instruction::new(Op::CopyLogical, Some(arm.payload.ty), Some(copy), vec![id(given)]),
                Instruction::new(Op::Store, None, None, vec![id(arm.payload.variable), id(copy)]),
            ];
            code.extend(arm.resets.iter().map(|&(variable, value)| Instruction::new(Op::Store, None, None, vec![id(variable), id(value)])));
            code.extend([
                Instruction::new(Op::FunctionCall, Some(void), Some(call), vec![id(arm.entry)]),
                Instruction::new(Op::Load, Some(arm.payload.ty), Some(returned), vec![id(arm.payload.variable)]),
                Instruction::new(Op::CopyLogical, Some(ty), Some(result), vec![id(returned)]),
                Instruction::new(Op::Store, None, None, vec![id(payload), id(result)]),
            ]);
            Block { label: Some(Instruction::new(Op::Label, None, Some(label), vec![])), instructions: code }
        };
        let done = Instruction::new(Op::Return, None, None, vec![]);
        // With one callable every valid slot is its own.
        let blocks = if let [arm] = arms.as_slice() {
            let mut only = body(arm, start);
            only.instructions.push(done);
            vec![only]
        } else {
            let mut switch = vec![Operand::IdRef(slot), Operand::IdRef(end)];
            let mut blocks = Vec::new();
            for (arm, &label) in arms.iter().zip(&labels) {
                switch.extend([Operand::LiteralBit32(arm.slot), Operand::IdRef(label)]);
                let mut case = body(arm, label);
                case.instructions.push(Instruction::new(Op::Branch, None, None, vec![Operand::IdRef(end)]));
                blocks.push(case);
            }
            blocks.insert(0, Block { label: Some(Instruction::new(Op::Label, None, Some(start), vec![])), instructions: vec![
                Instruction::new(Op::SelectionMerge, None, None, vec![Operand::IdRef(end), Operand::SelectionControl(SelectionControl::NONE)]),
                Instruction::new(Op::Switch, None, None, switch),
            ] });
            blocks.push(Block { label: Some(Instruction::new(Op::Label, None, Some(end), vec![])), instructions: vec![done] });
            blocks
        };
        dispatchers.insert(payload, function);
        module.functions.push(Function {
            def: Some(Instruction::new(Op::Function, Some(void), Some(function),
                vec![Operand::FunctionControl(FunctionControl::NONE), Operand::IdRef(signature)])),
            parameters: vec![Instruction::new(Op::FunctionParameter, Some(uint), Some(slot), vec![])],
            blocks,
            end: Some(Instruction::new(Op::FunctionEnd, None, None, vec![])),
        });
    }
    for instruction in module.functions.iter_mut().flat_map(|f| f.all_inst_iter_mut()) {
        if instruction.class.opcode != Op::ExecuteCallableKHR { continue; }
        let Some(&dispatcher) = dispatchers.get(&id_of(&instruction.operands[1])?) else { continue };
        *instruction = Instruction::new(Op::FunctionCall, Some(void), Some(fresh()),
            vec![Operand::IdRef(dispatcher), instruction.operands[0].clone()]);
    }
    module.entry_points[0].operands.extend(interface);
    module.header.as_mut().unwrap().bound = next;
    Ok(())
}

impl crate::Compiler {
    /// Check a module with the validator inside the pinned Slang toolchain.
    /// Tests run it on programs vork assembles without Slang.
    pub fn validate_spirv(&self, code: &[u8]) -> Result<()> {
        let words: Vec<u32> = code.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        // The pinned C ABI reads the words during the call and keeps nothing.
        let valid = unsafe {
            let library = libloading::Library::new(self.spirv_opt_path()?).context("load pinned Slang validator")?;
            let validate = library.get::<unsafe extern "C" fn(*const u32, i32) -> bool>(b"glslang_validateSPIRV\0")?;
            validate(words.as_ptr(), words.len().try_into()?)
        };
        ensure!(valid && code.len() % 4 == 0, "invalid SPIR-V (the validator's reasons are on stderr)");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAYLOAD: &str = "struct Call { float3 p; uint base; float4 result; };
        [[vk::binding(0,0)]] StructuredBuffer<float4> table; [[vk::binding(1,0)]] RWStructuredBuffer<float4> film;";
    const DENSITY: &str = "call.result = table[call.base] * dot(call.p, float3(0.5));";

    fn compile(stage: &str, source: &str) -> Vec<u8> {
        crate::Compiler::discover().compile_modules(&[("probe", source)], "probe", &[("main", stage)],
            &["-target", "spirv", "-emit-spirv-directly", "-O2", "-fvk-use-entrypoint-name"]).expect(source)
    }
    fn caller(body: &str) -> Vec<u8> {
        compile("raygeneration", &format!("{PAYLOAD}
            struct Sensor {{ float wavelength; float response; }};
            [shader(\"raygeneration\")] void main() {{ uint2 id = DispatchRaysIndex().xy; {body} }}"))
    }
    fn callable(globals: &str, body: &str) -> Vec<u8> {
        compile("callable", &format!("{PAYLOAD} {globals} [shader(\"callable\")] void main(inout Call call) {{ {body} }}"))
    }
    /// The straight integrator's shape: values that must survive every call.
    fn integrator() -> Vec<u8> {
        caller("float4 sum = 0; float t = 0;
            for (uint i = 0; i < 8; ++i) {
                Call call = { float3(id, t), i, 0 };
                CallShader(14u + (id.x & 3u), call);
                sum += call.result; t += call.result.w;
            }
            film[id.x] = sum;")
    }
    fn count(module: &Module, op: Op) -> usize { module.all_inst_iter().filter(|i| i.class.opcode == op).count() }
    fn join(caller: &[u8], callables: &[(u32, &[u8])]) -> Module {
        let code = splice_callables(caller, callables).unwrap();
        crate::Compiler::discover().validate_spirv(&code).unwrap();
        assert_eq!(code, splice_callables(caller, callables).unwrap(), "the same inputs must give the same cache key");
        let module = load(&code).unwrap();
        let ids: Vec<u32> = module.all_inst_iter().filter_map(|i| i.result_id).collect();
        assert_eq!(ids.len(), ids.iter().collect::<HashSet<_>>().len(), "an id is declared twice");
        let types: Vec<_> = module.types_global_values.iter().filter(|i| unique_type(i.class.opcode))
            .map(|i| (i.class.opcode, i.operands.clone())).collect();
        assert_eq!(types.len(), types.iter().collect::<HashSet<_>>().len(), "a type is declared twice");
        for list in [&module.capabilities, &module.extensions] {
            assert_eq!(list.len(), list.iter().map(|i| format!("{:?}", i.operands)).collect::<HashSet<_>>().len());
        }
        module
    }
    fn refusal(caller: &[u8], callables: &[(u32, &[u8])]) -> String {
        format!("{:#}", splice_callables(caller, callables).unwrap_err())
    }

    #[test]
    fn one_callable_becomes_a_plain_call() {
        let (caller, density) = (integrator(), callable("", DENSITY));
        assert!(count(&load(&caller).unwrap(), Op::ExecuteCallableKHR) > 0);
        let module = join(&caller, &[(14, &density)]);
        assert_eq!(count(&module, Op::ExecuteCallableKHR), 0);
        assert_eq!(module.entry_points.len(), 1);
        for class in [StorageClass::CallableDataKHR, StorageClass::IncomingCallableDataKHR] {
            assert_eq!(variables(&module, class).count(), 0);
        }
        // Both halves still reach the one table they read, at its binding.
        let views = module.types_global_values.iter().filter(|i| i.class.opcode == Op::Variable
            && decoration(&module, i.result_id.unwrap(), Decoration::Binding) == Some(&Operand::LiteralBit32(0))).count();
        assert_eq!(views, 1, "only the density reads the table here");
        // The validator these tests lean on does refuse a bad module.
        let mut broken = module.clone();
        broken.entry_points[0].operands.pop();
        let code: Vec<u8> = broken.assemble().into_iter().flat_map(u32::to_le_bytes).collect();
        assert!(crate::Compiler::discover().validate_spirv(&code).is_err());
    }

    #[test]
    fn several_media_keep_their_slots() {
        // The same program twice gives the most clashes: every id, type and constant.
        let (first, other) = (callable("", DENSITY), callable("", "call.result = float4(call.p, 1.0);"));
        let module = join(&integrator(), &[(14, &first), (15, &other), (17, &first)]);
        assert_eq!(count(&module, Op::ExecuteCallableKHR), 0);
        let switch = module.all_inst_iter().find(|i| i.class.opcode == Op::Switch
            && i.operands.contains(&Operand::LiteralBit32(17))).expect("dispatch on the slot");
        let slots: Vec<_> = switch.operands.iter().filter_map(|o| if let Operand::LiteralBit32(v) = o { Some(*v) } else { None }).collect();
        assert_eq!(slots, [14, 15, 17]);
        // Neither program finds this input in the caller, so the first brings it for both.
        let sized = callable("", "call.result = float4(DispatchRaysDimensions().xyz, call.p.x);");
        let module = join(&integrator(), &[(14, &sized), (15, &sized)]);
        assert_eq!(variables(&module, StorageClass::Input).count(), 2);
    }

    #[test]
    fn programs_are_matched_by_payload() {
        let caller = caller("Sensor sensor = { 550.0, 0.0 }; CallShader(3u, sensor);
            Call call = { float3(id, 0), id.y, 0 }; CallShader(14u, call);
            film[id.x] = call.result * sensor.response;");
        let density = callable("", DENSITY);
        let sensor = compile("callable", "struct Sensor { float wavelength; float response; };
            [shader(\"callable\")] void main(inout Sensor s) { s.response = 1.0 / s.wavelength; }");
        let module = join(&caller, &[(14, &density), (3, &sensor)]);
        assert_eq!(count(&module, Op::ExecuteCallableKHR), 0);
        assert_eq!(count(&module, Op::Switch), 0, "each payload has one program");
        assert!(refusal(&caller, &[(14, &density)]).contains("a payload that no program takes"));
    }

    #[test]
    fn a_callable_brings_what_its_caller_lacks() {
        let density = callable("[[vk::binding(7,2)]] Texture3D<float> grid; [[vk::binding(8,2)]] SamplerState filter;",
            "uint3 size; grid.GetDimensions(size.x, size.y, size.z);
             int64_t wide = int64_t(call.base) << 33;
             call.result = grid.SampleLevel(filter, call.p, 0) * float(wide) + float(DispatchRaysIndex().x + size.x);");
        let own = load(&integrator()).unwrap();
        let module = join(&integrator(), &[(14, &density)]);
        assert!(module.capabilities.len() > own.capabilities.len());
        assert!(module.annotations.iter().any(|i| i.operands.get(1) == Some(&Operand::Decoration(Decoration::Binding))
            && i.operands.get(2) == Some(&Operand::LiteralBit32(7))));
        // Both halves read the launch index. An entry point may declare it once.
        assert_eq!(variables(&module, StorageClass::Input).count(), 1);
    }

    #[test]
    fn programs_that_cannot_be_joined_say_why() {
        let density = callable("", DENSITY);
        let other = compile("callable", "struct Call { float a; }; [shader(\"callable\")] void main(inout Call c) { c.a += 1; }");
        assert!(refusal(&integrator(), &[(14, &other)]).contains("never dispatches the payload of callable 14"));
        assert!(refusal(&integrator(), &[(14, &density), (15, &other)]).contains("never dispatches the payload of callable 15"));
        assert!(refusal(&integrator(), &[(14, &integrator())]).contains("program 14 is not a callable"));
        assert!(refusal(&integrator(), &[(14, &[1, 2, 3])]).contains("callable 14"));
        assert!(refusal(&integrator(), &[]).contains("no callable"));
        // The caller writes the film. A density that reads it would see two
        // views of one buffer, which the compiler may assume never overlap.
        let reader = callable("", "call.result = film[call.base];");
        assert!(refusal(&integrator(), &[(14, &reader)]).contains("callable 14 shares resource (0, 1)"));
        // The same holds between two programs that share a buffer their caller lacks.
        let log = "[[vk::binding(2,0)]] RWStructuredBuffer<float4> log;";
        let (writes, reads) = (callable(log, "log[call.base] = 1; call.result = 0;"), callable(log, "call.result = log[call.base];"));
        for pair in [[(14, &*writes), (15, &*reads)], [(14, &*reads), (15, &*writes)]] {
            assert!(refusal(&integrator(), &pair).contains("callable 15 shares resource (0, 2)"));
        }
        join(&integrator(), &[(14, &reads), (15, &reads)]);
        let nested = callable("", "Call inner = call; CallShader(2u, inner); call.result = inner.result;");
        assert!(refusal(&integrator(), &[(14, &nested)]).contains("dispatches callables itself"));
    }

    /// Three buffers: `through` a call, a select and a phi reach one store, the last is only read.
    #[test]
    fn writes_are_found_through_calls_selects_and_phis() {
        use rspirv::dr::Builder;
        use rspirv::spirv::{Capability, SelectionControl};
        for through in ["call", "select", "phi"] {
            let mut b = Builder::new();
            b.capability(Capability::VariablePointersStorageBuffer);
            let (void, bool_, float) = (b.type_void(), b.type_bool(), b.type_float(32, None));
            let buffer = b.type_struct([float]);
            let (whole, field) = (b.type_pointer(None, StorageClass::StorageBuffer, buffer), b.type_pointer(None, StorageClass::StorageBuffer, float));
            let int = b.type_int(32, 0);
            let (zero, one, yes) = (b.constant_bit32(int, 0), b.constant_bit32(float, 0), b.constant_true(bool_));
            let variables: Vec<u32> = (0..3).map(|binding| {
                let variable = b.variable(whole, None, StorageClass::StorageBuffer, None);
                b.decorate(variable, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
                b.decorate(variable, Decoration::Binding, [Operand::LiteralBit32(binding)]);
                variable
            }).collect();
            let (nothing, writer) = (b.type_function(void, []), b.type_function(void, [field]));
            let store = b.begin_function(void, None, FunctionControl::NONE, writer).unwrap();
            let parameter = b.function_parameter(field).unwrap();
            b.begin_block(None).unwrap();
            b.store(parameter, one, None, []).unwrap();
            b.ret().unwrap();
            b.end_function().unwrap();
            b.begin_function(void, None, FunctionControl::NONE, nothing).unwrap();
            let entry = b.begin_block(None).unwrap();
            let fields: Vec<u32> = variables.iter().map(|&v| b.access_chain(field, None, v, [zero]).unwrap()).collect();
            b.load(float, None, fields[2], None, []).unwrap();
            let expected = match through {
                "call" => {
                    b.function_call(void, None, store, [fields[0]]).unwrap();
                    [true, false, false]
                }
                "select" => {
                    let either = b.select(field, None, yes, fields[0], fields[1]).unwrap();
                    b.store(either, one, None, []).unwrap();
                    [true, true, false]
                }
                _ => {
                    let (other, after) = (b.id(), b.id());
                    b.selection_merge(after, SelectionControl::NONE).unwrap();
                    b.branch_conditional(yes, other, after, []).unwrap();
                    b.begin_block(Some(other)).unwrap();
                    b.branch(after).unwrap();
                    b.begin_block(Some(after)).unwrap();
                    let either = b.phi(field, None, [(fields[0], entry), (fields[1], other)]).unwrap();
                    b.store(either, one, None, []).unwrap();
                    [true, true, false]
                }
            };
            b.ret().unwrap();
            b.end_function().unwrap();
            let found = resources(&b.module()).unwrap();
            assert_eq!([found[&(0, 0)], found[&(0, 1)], found[&(0, 2)]], expected, "{through}");
        }
    }
}
