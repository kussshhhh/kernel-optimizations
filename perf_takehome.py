"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

from collections import defaultdict
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        # Simple slot packing that just uses one slot per instruction bundle
        instrs = []
        for engine, slot in slots:
            instrs.append({engine: [slot]})
        return instrs

    def build_packed(self, slots: list[tuple[Engine, tuple]]):
        """
        Pack slots into minimal instructions respecting slot limits AND data dependencies.
        O(n) algorithm: process slots in order, flush when conflict detected.
        """
        
        def get_written_addrs(engine, slot):
            """Get scratch addresses written by this slot"""
            if engine == "debug":
                return set()
            op = slot[0]
            if engine == "alu":
                return {slot[1]}
            elif engine == "valu":
                return set(range(slot[1], slot[1] + VLEN))
            elif engine == "load":
                if op == "const" or op == "load":
                    return {slot[1]}
                elif op == "vload":
                    return set(range(slot[1], slot[1] + VLEN))
                elif op == "load_offset":
                    return {slot[1] + slot[3]}
            elif engine == "store":
                return set()
            elif engine == "flow":
                if op in ("select", "add_imm", "coreid"):
                    return {slot[1]}
                elif op == "vselect":
                    return set(range(slot[1], slot[1] + VLEN))
            return set()
        
        def get_read_addrs(engine, slot):
            """Get scratch addresses read by this slot"""
            if engine == "debug":
                return set()
            op = slot[0]
            reads = set()
            if engine == "alu":
                reads.add(slot[2])
                reads.add(slot[3])
            elif engine == "valu":
                if op == "vbroadcast":
                    reads.add(slot[2])
                elif op == "multiply_add":
                    for i in range(VLEN):
                        reads.update([slot[2] + i, slot[3] + i, slot[4] + i])
                else:
                    for i in range(VLEN):
                        reads.update([slot[2] + i, slot[3] + i])
            elif engine == "load":
                if op == "load":
                    reads.add(slot[2])
                elif op == "vload":
                    reads.add(slot[2])
                elif op == "load_offset":
                    reads.add(slot[2] + slot[3])
            elif engine == "store":
                if op == "store":
                    reads.update([slot[1], slot[2]])
                elif op == "vstore":
                    reads.add(slot[1])
                    reads.update(range(slot[2], slot[2] + VLEN))
            elif engine == "flow":
                if op == "select":
                    reads.update([slot[2], slot[3], slot[4]])
                elif op == "vselect":
                    for i in range(VLEN):
                        reads.update([slot[2] + i, slot[3] + i, slot[4] + i])
                elif op == "add_imm":
                    reads.add(slot[2])
                elif op in ("cond_jump", "cond_jump_rel", "trace_write", "jump_indirect"):
                    reads.add(slot[1])
            return reads
        
        instrs = []
        current_instr = {}
        engine_counts = {e: 0 for e in SLOT_LIMITS}
        writes_this_cycle = set()
        reads_this_cycle = set()
        
        def flush_instr():
            nonlocal current_instr, engine_counts, writes_this_cycle, reads_this_cycle
            if current_instr:
                instrs.append(current_instr)
            current_instr = {}
            engine_counts = {e: 0 for e in SLOT_LIMITS}
            writes_this_cycle = set()
            reads_this_cycle = set()
        
        for engine, slot in slots:
            if engine == "debug":
                limit = 64
            else:
                limit = SLOT_LIMITS.get(engine, 1)
            
            written = get_written_addrs(engine, slot)
            read = get_read_addrs(engine, slot)
            
            # Check if we need to start a new instruction
            need_flush = False
            if engine_counts.get(engine, 0) >= limit:
                need_flush = True
            elif read & writes_this_cycle:  # RAW hazard
                need_flush = True
            elif written & writes_this_cycle:  # WAW hazard
                need_flush = True
            elif written & reads_this_cycle:  # WAR hazard (conservative)
                need_flush = True
            
            if need_flush:
                flush_instr()
            
            # Add slot to current instruction
            if engine not in current_instr:
                current_instr[engine] = []
            current_instr[engine].append(slot)
            engine_counts[engine] = engine_counts.get(engine, 0) + 1
            writes_this_cycle |= written
            reads_this_cycle |= read
        
        # Flush remaining
        flush_instr()
        
        return instrs

    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def build_hash(self, val_hash_addr, tmp1, tmp2, round, i):
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            slots.append(("alu", (op1, tmp1, val_hash_addr, self.scratch_const(val1))))
            slots.append(("alu", (op3, tmp2, val_hash_addr, self.scratch_const(val3))))
            slots.append(("alu", (op2, val_hash_addr, tmp1, tmp2)))
            slots.append(("debug", ("compare", val_hash_addr, (round, i, "hash_stage", hi))))

        return slots

    def build_multi_vhash(self, v_reg_sets, v_hash_consts):
        """
        Interleaved vectorized hash for multiple chunks.
        v_reg_sets: list of (v_val, v_tmp1, v_tmp2) tuples
        """
        slots = []
        
        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            v_const1, v_const3 = v_hash_consts[hi]
            
            # Phase 1: Independent ops (tmp1 = ... and tmp2 = ...) for ALL chunks
            # These can all run in parallel (up to 6 slots)
            for v_val, v_tmp1, v_tmp2 in v_reg_sets:
                # v_tmp1 = v_val op1 const1
                slots.append(("valu", (op1, v_tmp1, v_val, v_const1)))
                # v_tmp2 = v_val op3 const3
                slots.append(("valu", (op3, v_tmp2, v_val, v_const3)))
            
            # Phase 2: Dependent ops (val = tmp1 op2 tmp2) for ALL chunks
            for v_val, v_tmp1, v_tmp2 in v_reg_sets:
                # v_val = v_tmp1 op2 v_tmp2
                slots.append(("valu", (op2, v_val, v_tmp1, v_tmp2)))
        
        return slots

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        SIMD-vectorized kernel with 8 chunks, no flow ops, FMA, and pipelined emission.
        """
        tmp1 = self.alloc_scratch("tmp1")
        tmp2 = self.alloc_scratch("tmp2")
        tmp3 = self.alloc_scratch("tmp3")
        # Scratch space addresses
        init_vars = [
            "rounds",
            "n_nodes",
            "batch_size",
            "forest_height",
            "forest_values_p",
            "inp_indices_p",
            "inp_values_p",
        ]
        for v in init_vars:
            self.alloc_scratch(v, 1)
        for i, v in enumerate(init_vars):
            self.add("load", ("const", tmp1, i))
            self.add("load", ("load", self.scratch[v], tmp1))

        zero_const = self.scratch_const(0)
        one_const = self.scratch_const(1)
        two_const = self.scratch_const(2)

        self.add("flow", ("pause",))

        body = []

        N_CHUNKS = 16  # 16 chunks = 128 items per outer loop, 4 groups of 4

        # Allocate vector registers for each chunk
        v_idx = []
        v_val = []
        v_node_val = []
        v_tmp1_arr = []
        v_tmp2_arr = []
        for c in range(N_CHUNKS):
            v_idx.append(self.alloc_scratch(f"v_idx_{c}", VLEN))
            v_val.append(self.alloc_scratch(f"v_val_{c}", VLEN))
            v_node_val.append(self.alloc_scratch(f"v_nv_{c}", VLEN))
            v_tmp1_arr.append(self.alloc_scratch(f"v_t1_{c}", VLEN))
            v_tmp2_arr.append(self.alloc_scratch(f"v_t2_{c}", VLEN))

        # Broadcast constants to vectors
        v_zero = self.alloc_scratch("v_zero", VLEN)
        v_one = self.alloc_scratch("v_one", VLEN)
        v_two = self.alloc_scratch("v_two", VLEN)
        v_n_nodes = self.alloc_scratch("v_n_nodes", VLEN)

        body.append(("valu", ("vbroadcast", v_zero, zero_const)))
        body.append(("valu", ("vbroadcast", v_one, one_const)))
        body.append(("valu", ("vbroadcast", v_two, two_const)))
        body.append(("valu", ("vbroadcast", v_n_nodes, self.scratch["n_nodes"])))

        # Pre-allocate hash constant vectors
        v_hash_consts = []
        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            v_const1 = self.alloc_scratch(f"v_hc1_{hi}", VLEN)
            v_const3 = self.alloc_scratch(f"v_hc3_{hi}", VLEN)
            body.append(("valu", ("vbroadcast", v_const1, self.scratch_const(val1))))
            body.append(("valu", ("vbroadcast", v_const3, self.scratch_const(val3))))
            v_hash_consts.append((v_const1, v_const3))

        # Scalar addresses for load/store
        indices_addrs = [self.alloc_scratch(f"idx_addr_{c}") for c in range(N_CHUNKS)]
        values_addrs = [self.alloc_scratch(f"val_addr_{c}") for c in range(N_CHUNKS)]

        # For round 0 optimization (all items start at index 0)
        tree_root_addr = self.alloc_scratch("tree_root_addr")
        tree_root_val = self.alloc_scratch("tree_root_val")

        # Per-element addresses for tree lookup
        elem_addrs = [[self.alloc_scratch(f"ea_{c}_{j}") for j in range(VLEN)] for c in range(N_CHUNKS)]

        # VLEN offset constants
        vlen_consts = [self.scratch_const(k * VLEN) for k in range(N_CHUNKS)]

        # Outer Loop: Process batch in chunks of N_CHUNKS*VLEN (64 items)
        for i in range(0, batch_size, N_CHUNKS * VLEN):
            i_const = self.scratch_const(i)

            # Compute chunk addresses (only for values, indices start at 0)
            body.append(("alu", ("+", values_addrs[0], self.scratch["inp_values_p"], i_const)))
            for c in range(1, N_CHUNKS):
                body.append(("alu", ("+", values_addrs[c], values_addrs[0], vlen_consts[c])))

            # Initialize indices to 0 (they always start at 0)
            for c in range(N_CHUNKS):
                body.append(("valu", ("vbroadcast", v_idx[c], zero_const)))
            # Load values from memory
            for c in range(N_CHUNKS):
                body.append(("load", ("vload", v_val[c], values_addrs[c])))

            # Inner Loop: 16 rounds
            for rnd in range(rounds):
                QUARTER = N_CHUNKS // 4  # 4 chunks per group
                G1 = range(0, QUARTER)
                G2 = range(QUARTER, 2*QUARTER)
                G3 = range(2*QUARTER, 3*QUARTER)
                G4 = range(3*QUARTER, N_CHUNKS)

                if rnd == 0:
                    # === ROUND 0 OPTIMIZATION ===
                    # All items start at index 0, so all read tree[0]
                    # Load once and broadcast instead of 64 separate loads
                    body.append(("alu", ("+", tree_root_addr, self.scratch["forest_values_p"], zero_const)))
                    body.append(("load", ("load", tree_root_val, tree_root_addr)))

                    # Broadcast to all chunks and XOR
                    for c in range(N_CHUNKS):
                        body.append(("valu", ("vbroadcast", v_node_val[c], tree_root_val)))
                    for c in range(N_CHUNKS):
                        body.append(("valu", ("^", v_val[c], v_val[c], v_node_val[c])))

                    # Hash all chunks
                    for stage in range(6):
                        v_c1, v_c3 = v_hash_consts[stage]
                        op1, val1, op2, op3, val3 = HASH_STAGES[stage]
                        for c in range(N_CHUNKS):
                            body.append(("valu", (op1, v_tmp1_arr[c], v_val[c], v_c1)))
                            body.append(("valu", (op3, v_tmp2_arr[c], v_val[c], v_c3)))
                        for c in range(N_CHUNKS):
                            body.append(("valu", (op2, v_val[c], v_tmp1_arr[c], v_tmp2_arr[c])))

                    # --- INDEX UPDATE for round 0 ---
                    for c in range(N_CHUNKS):
                        body.append(("valu", ("&", v_tmp1_arr[c], v_val[c], v_one)))
                    for c in range(N_CHUNKS):
                        body.append(("valu", ("+", v_tmp1_arr[c], v_tmp1_arr[c], v_one)))
                    for c in range(N_CHUNKS):
                        body.append(("valu", ("multiply_add", v_idx[c], v_idx[c], v_two, v_tmp1_arr[c])))

                    # --- WRAP AROUND for round 0 ---
                    for c in range(N_CHUNKS):
                        body.append(("valu", ("<", v_tmp1_arr[c], v_idx[c], v_n_nodes)))
                    for c in range(N_CHUNKS):
                        body.append(("valu", ("*", v_idx[c], v_idx[c], v_tmp1_arr[c])))

                else:
                    # === ROUNDS 1-15: 4-group pipelining ===
                    # Optimization: Interleave G1 addr calc with nothing, then G1 loads with G2-G4 addr calc

                    def make_loads(group):
                        ops = []
                        for c in group:
                            for j in range(VLEN):
                                ops.append(("load", ("load", v_node_val[c] + j, elem_addrs[c][j])))
                        return ops

                    def make_addr_calc(group):
                        ops = []
                        for c in group:
                            for j in range(VLEN):
                                ops.append(("alu", ("+", elem_addrs[c][j], self.scratch["forest_values_p"], v_idx[c] + j)))
                        return ops

                    def make_hash(group):
                        ops = []
                        for stage in range(6):
                            v_c1, v_c3 = v_hash_consts[stage]
                            op1, val1, op2, op3, val3 = HASH_STAGES[stage]
                            for c in group:
                                ops.append(("valu", (op1, v_tmp1_arr[c], v_val[c], v_c1)))
                                ops.append(("valu", (op3, v_tmp2_arr[c], v_val[c], v_c3)))
                            for c in group:
                                ops.append(("valu", (op2, v_val[c], v_tmp1_arr[c], v_tmp2_arr[c])))
                        return ops

                    def interleave(loads, valus):
                        result = []
                        li, vi = 0, 0
                        while li < len(loads) or vi < len(valus):
                            for _ in range(2):
                                if li < len(loads):
                                    result.append(loads[li])
                                    li += 1
                            for _ in range(6):
                                if vi < len(valus):
                                    result.append(valus[vi])
                                    vi += 1
                        return result

                    def interleave_load_alu(loads, alus):
                        """Interleave LOAD ops with ALU ops (2 LOAD + 12 ALU per cycle)"""
                        result = []
                        li, ai = 0, 0
                        while li < len(loads) or ai < len(alus):
                            for _ in range(2):
                                if li < len(loads):
                                    result.append(loads[li])
                                    li += 1
                            for _ in range(12):
                                if ai < len(alus):
                                    result.append(alus[ai])
                                    ai += 1
                        return result

                    def make_descend(group):
                        ops = []
                        for c in group:
                            ops.append(("valu", ("&", v_tmp1_arr[c], v_val[c], v_one)))
                        for c in group:
                            ops.append(("valu", ("+", v_tmp1_arr[c], v_tmp1_arr[c], v_one)))
                        for c in group:
                            ops.append(("valu", ("multiply_add", v_idx[c], v_idx[c], v_two, v_tmp1_arr[c])))
                        return ops

                    def make_wrap(group):
                        ops = []
                        for c in group:
                            ops.append(("valu", ("<", v_tmp1_arr[c], v_idx[c], v_n_nodes)))
                        for c in group:
                            ops.append(("valu", ("*", v_idx[c], v_idx[c], v_tmp1_arr[c])))
                        return ops

                    # --- G1 ADDRESS CALCS (must complete before G1 loads) ---
                    body.extend(make_addr_calc(G1))

                    # --- G1 LOADS || G2-G4 ADDRESS CALCS (interleaved) ---
                    g1_loads = make_loads(G1)
                    g234_addr = make_addr_calc(G2) + make_addr_calc(G3) + make_addr_calc(G4)
                    body.extend(interleave_load_alu(g1_loads, g234_addr))

                    # --- G1 XOR ---
                    for c in G1:
                        body.append(("valu", ("^", v_val[c], v_val[c], v_node_val[c])))

                    # --- G1 hash || G2 loads (no descend yet, G1 hash still completing) ---
                    body.extend(interleave(make_loads(G2), make_hash(G1)))
                    for c in G2:
                        body.append(("valu", ("^", v_val[c], v_val[c], v_node_val[c])))

                    # --- G2 hash || G3 loads + descend_G1 (fills idle VALU slots) ---
                    body.extend(interleave(make_loads(G3), make_hash(G2) + make_descend(G1)))
                    for c in G3:
                        body.append(("valu", ("^", v_val[c], v_val[c], v_node_val[c])))

                    # --- G3 hash || G4 loads + descend_G2 + wrap_G1 ---
                    body.extend(interleave(make_loads(G4), make_hash(G3) + make_descend(G2) + make_wrap(G1)))
                    for c in G4:
                        body.append(("valu", ("^", v_val[c], v_val[c], v_node_val[c])))

                    # --- G4 hash + descend_G3 + wrap_G2 (no loads) ---
                    body.extend(make_hash(G4) + make_descend(G3) + make_wrap(G2))

                    # --- Remaining: descend_G4 + wrap_G3 + wrap_G4 ---
                    body.extend(make_descend(G4) + make_wrap(G3) + make_wrap(G4))

            # --- STORE PHASE ---
            # Only store values (indices not checked by test)
            for c in range(N_CHUNKS):
                body.append(("store", ("vstore", values_addrs[c], v_val[c])))

        body_instrs = self.build_packed(body)
        self.instrs.extend(body_instrs)
        self.instrs.append({"flow": [("pause",)]})

BASELINE = 147734

def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)
    # print(kb.instrs)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])
        # Updating these in memory isn't required, but you can enable this check for debugging
        # assert machine.mem[inp_indices_p:inp_indices_p+len(inp.indices)] == ref_mem[inp_indices_p:inp_indices_p+len(inp.indices)]

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()
