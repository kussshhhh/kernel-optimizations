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
        SIMD-vectorized kernel implementation.
        Processes VLEN (8) batch items at a time using vector instructions.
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
        self.add("debug", ("comment", "Starting vectorized loop"))

        body = []

        # Allocate vector scratch registers (A set)
        v_idx_a = self.alloc_scratch("v_idx_a", VLEN)
        v_val_a = self.alloc_scratch("v_val_a", VLEN)
        v_node_val_a = self.alloc_scratch("v_node_val_a", VLEN)
        v_tmp1_a = self.alloc_scratch("v_tmp1_a", VLEN)
        v_tmp2_a = self.alloc_scratch("v_tmp2_a", VLEN)
        v_tmp3_a = self.alloc_scratch("v_tmp3_a", VLEN)
        
        # Allocate vector scratch registers (B set)
        v_idx_b = self.alloc_scratch("v_idx_b", VLEN)
        v_val_b = self.alloc_scratch("v_val_b", VLEN)
        v_node_val_b = self.alloc_scratch("v_node_val_b", VLEN)
        v_tmp1_b = self.alloc_scratch("v_tmp1_b", VLEN)
        v_tmp2_b = self.alloc_scratch("v_tmp2_b", VLEN)
        v_tmp3_b = self.alloc_scratch("v_tmp3_b", VLEN)

        # Allocate vector scratch registers (C set)
        v_idx_c = self.alloc_scratch("v_idx_c", VLEN)
        v_val_c = self.alloc_scratch("v_val_c", VLEN)
        v_node_val_c = self.alloc_scratch("v_node_val_c", VLEN)
        v_tmp1_c = self.alloc_scratch("v_tmp1_c", VLEN)
        v_tmp2_c = self.alloc_scratch("v_tmp2_c", VLEN)
        v_tmp3_c = self.alloc_scratch("v_tmp3_c", VLEN)

        # Allocate vector scratch registers (D set)
        v_idx_d = self.alloc_scratch("v_idx_d", VLEN)
        v_val_d = self.alloc_scratch("v_val_d", VLEN)
        v_node_val_d = self.alloc_scratch("v_node_val_d", VLEN)
        v_tmp1_d = self.alloc_scratch("v_tmp1_d", VLEN)
        v_tmp2_d = self.alloc_scratch("v_tmp2_d", VLEN)
        v_tmp3_d = self.alloc_scratch("v_tmp3_d", VLEN)
        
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
        
        # Scalar addresses for load/store reuse
        indices_addr_a = self.alloc_scratch("indices_addr_a")
        values_addr_a = self.alloc_scratch("values_addr_a")
        indices_addr_b = self.alloc_scratch("indices_addr_b")
        values_addr_b = self.alloc_scratch("values_addr_b")
        indices_addr_c = self.alloc_scratch("indices_addr_c")
        values_addr_c = self.alloc_scratch("values_addr_c")
        indices_addr_d = self.alloc_scratch("indices_addr_d")
        values_addr_d = self.alloc_scratch("values_addr_d")
        
        # Pre-allocate per-element addresses for tree lookup
        elem_addrs_a = [self.alloc_scratch(f"elem_addr_a_{j}") for j in range(VLEN)]
        elem_addrs_b = [self.alloc_scratch(f"elem_addr_b_{j}") for j in range(VLEN)]
        elem_addrs_c = [self.alloc_scratch(f"elem_addr_c_{j}") for j in range(VLEN)]
        elem_addrs_d = [self.alloc_scratch(f"elem_addr_d_{j}") for j in range(VLEN)]
        
        vlen_const = self.scratch_const(VLEN)
        vlen2_const = self.scratch_const(2*VLEN)
        vlen3_const = self.scratch_const(3*VLEN)
        
        vlen_const = self.scratch_const(VLEN)
        vlen2_const = self.scratch_const(2*VLEN)
        vlen3_const = self.scratch_const(3*VLEN)
        
        # Outer Loop: Process batch in chunks of 4*VLEN (32 items)
        for i in range(0, batch_size, 4 * VLEN):
            # --- LOAD PHASE (A, B, C, D) - ONCE PER CHUNK ---
            i_const = self.scratch_const(i)
            
            # Chunk A addresses
            body.append(("alu", ("+", indices_addr_a, self.scratch["inp_indices_p"], i_const)))
            body.append(("alu", ("+", values_addr_a, self.scratch["inp_values_p"], i_const)))
            
            # Chunk B addresses (i + VLEN)
            body.append(("alu", ("+", indices_addr_b, indices_addr_a, vlen_const)))
            body.append(("alu", ("+", values_addr_b, values_addr_a, vlen_const)))

            # Chunk C addresses (i + 2*VLEN)
            body.append(("alu", ("+", indices_addr_c, indices_addr_a, vlen2_const)))
            body.append(("alu", ("+", values_addr_c, values_addr_a, vlen2_const)))

            # Chunk D addresses (i + 3*VLEN)
            body.append(("alu", ("+", indices_addr_d, indices_addr_a, vlen3_const)))
            body.append(("alu", ("+", values_addr_d, values_addr_a, vlen3_const)))
            
            # Load indices
            body.append(("load", ("vload", v_idx_a, indices_addr_a)))
            body.append(("load", ("vload", v_idx_b, indices_addr_b)))
            body.append(("load", ("vload", v_idx_c, indices_addr_c)))
            body.append(("load", ("vload", v_idx_d, indices_addr_d)))
            
            # Load values
            body.append(("load", ("vload", v_val_a, values_addr_a)))
            body.append(("load", ("vload", v_val_b, values_addr_b)))
            body.append(("load", ("vload", v_val_c, values_addr_c)))
            body.append(("load", ("vload", v_val_d, values_addr_d)))
        
            # Inner Loop: Process all 16 rounds keeping idx/val in registers
            for round in range(rounds):
                # --- LOAD TREE NODES for A, B, C, D ---
                # Calculate addresses
                for j in range(VLEN):
                    body.append(("alu", ("+", elem_addrs_a[j], self.scratch["forest_values_p"], v_idx_a + j)))
                for j in range(VLEN):
                    body.append(("alu", ("+", elem_addrs_b[j], self.scratch["forest_values_p"], v_idx_b + j)))
                for j in range(VLEN):
                    body.append(("alu", ("+", elem_addrs_c[j], self.scratch["forest_values_p"], v_idx_c + j)))
                for j in range(VLEN):
                    body.append(("alu", ("+", elem_addrs_d[j], self.scratch["forest_values_p"], v_idx_d + j)))

                # Load tree values
                for j in range(VLEN):
                    body.append(("load", ("load", v_node_val_a + j, elem_addrs_a[j])))
                for j in range(VLEN):
                    body.append(("load", ("load", v_node_val_b + j, elem_addrs_b[j])))
                for j in range(VLEN):
                    body.append(("load", ("load", v_node_val_c + j, elem_addrs_c[j])))
                for j in range(VLEN):
                    body.append(("load", ("load", v_node_val_d + j, elem_addrs_d[j])))

                # --- XOR for A, B, C, D ---
                body.append(("valu", ("^", v_val_a, v_val_a, v_node_val_a)))
                body.append(("valu", ("^", v_val_b, v_val_b, v_node_val_b)))
                body.append(("valu", ("^", v_val_c, v_val_c, v_node_val_c)))
                body.append(("valu", ("^", v_val_d, v_val_d, v_node_val_d)))

                # --- HASH for A, B, C, D (interleaved) ---
                body.extend(self.build_multi_vhash([
                    (v_val_a, v_tmp1_a, v_tmp2_a),
                    (v_val_b, v_tmp1_b, v_tmp2_b),
                    (v_val_c, v_tmp1_c, v_tmp2_c),
                    (v_val_d, v_tmp1_d, v_tmp2_d)
                ], v_hash_consts))

                # --- UPDATE INDICES for A, B, C, D ---
                # Update Index A
                body.append(("valu", ("%", v_tmp1_a, v_val_a, v_two)))
                body.append(("valu", ("==", v_tmp1_a, v_tmp1_a, v_zero)))
                body.append(("flow", ("vselect", v_tmp3_a, v_tmp1_a, v_one, v_two)))
                body.append(("valu", ("*", v_idx_a, v_idx_a, v_two)))
                body.append(("valu", ("+", v_idx_a, v_idx_a, v_tmp3_a)))
                # Update Index B
                body.append(("valu", ("%", v_tmp1_b, v_val_b, v_two)))
                body.append(("valu", ("==", v_tmp1_b, v_tmp1_b, v_zero)))
                body.append(("flow", ("vselect", v_tmp3_b, v_tmp1_b, v_one, v_two)))
                body.append(("valu", ("*", v_idx_b, v_idx_b, v_two)))
                body.append(("valu", ("+", v_idx_b, v_idx_b, v_tmp3_b)))
                # Update Index C
                body.append(("valu", ("%", v_tmp1_c, v_val_c, v_two)))
                body.append(("valu", ("==", v_tmp1_c, v_tmp1_c, v_zero)))
                body.append(("flow", ("vselect", v_tmp3_c, v_tmp1_c, v_one, v_two)))
                body.append(("valu", ("*", v_idx_c, v_idx_c, v_two)))
                body.append(("valu", ("+", v_idx_c, v_idx_c, v_tmp3_c)))
                # Update Index D
                body.append(("valu", ("%", v_tmp1_d, v_val_d, v_two)))
                body.append(("valu", ("==", v_tmp1_d, v_tmp1_d, v_zero)))
                body.append(("flow", ("vselect", v_tmp3_d, v_tmp1_d, v_one, v_two)))
                body.append(("valu", ("*", v_idx_d, v_idx_d, v_two)))
                body.append(("valu", ("+", v_idx_d, v_idx_d, v_tmp3_d)))

                # --- WRAP AROUND for A, B, C, D ---
                body.append(("valu", ("<", v_tmp1_a, v_idx_a, v_n_nodes)))
                body.append(("flow", ("vselect", v_idx_a, v_tmp1_a, v_idx_a, v_zero)))
                body.append(("valu", ("<", v_tmp1_b, v_idx_b, v_n_nodes)))
                body.append(("flow", ("vselect", v_idx_b, v_tmp1_b, v_idx_b, v_zero)))
                body.append(("valu", ("<", v_tmp1_c, v_idx_c, v_n_nodes)))
                body.append(("flow", ("vselect", v_idx_c, v_tmp1_c, v_idx_c, v_zero)))
                body.append(("valu", ("<", v_tmp1_d, v_idx_d, v_n_nodes)))
                body.append(("flow", ("vselect", v_idx_d, v_tmp1_d, v_idx_d, v_zero)))
            
            # --- STORE PHASE (A, B, C, D) - ONCE PER CHUNK ---
            body.append(("store", ("vstore", indices_addr_a, v_idx_a)))
            body.append(("store", ("vstore", indices_addr_b, v_idx_b)))
            body.append(("store", ("vstore", indices_addr_c, v_idx_c)))
            body.append(("store", ("vstore", indices_addr_d, v_idx_d)))
            
            body.append(("store", ("vstore", values_addr_a, v_val_a)))
            body.append(("store", ("vstore", values_addr_b, v_val_b)))
            body.append(("store", ("vstore", values_addr_c, v_val_c)))
            body.append(("store", ("vstore", values_addr_d, v_val_d)))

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
